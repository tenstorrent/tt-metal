// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// hal_effects — what the HAL calls in LLK code do, taken from the HAL source.
//
// The Blackhole LLKs issue their work through `hal::` functions. Nothing here or on the
// Python side says what any of them does. The LLK functions that call the HAL are compiled
// to LLVM IR with everything inlined and constants folded, and what is left of a HAL call is
// read off the IR: the few things the hardware sees, each with the chain of calls (LLVM's
// inlinedAt) that led to it. For each LLK function there is one `hal_effects` fact, with one
// entry in `instances` per distinct outcome: a list of
//   k      issue   an instruction word given to __builtin_rvtt_ttinsn
//          store   a store through a pointer to volatile, or an `sw` in an asm statement
//          load    the same for a load
//          replay  __builtin_rvtt_ttreplay, with its four operands in `args`
//          call    a HAL function is called: stays also when the function does nothing
//          opaque  something not understood (`text`): its effect is NOT known
//   addr / value   the operands, as lists of the values each can have: `v` plus the unknowns
//          `t` = [[name, the bits it can set], ...] added to it, which is the shape of an
//          instruction word with run-time operands
//   at     the places in LLK code that led to it, innermost first:
//          [[file, line, offset, function, whether the HAL is what runs there], ...],
//          with "" for the file of the fact
//
// A template has no code of its own, so clang instantiates it: with every combination of its
// bool and enum parameters, and for an integer parameter with the arguments the parsed code
// uses, or else with SAMPLES. Such a parameter is "open": `open` gives its value in an
// instance, so that a result that depends on it is not taken for the only one, and `probe`
// marks an instance made only to see that. An instance the compiler rejects is dropped. A
// template over types, packs, objects or `auto` (`generic`) is only seen inlined in its
// callers. `hal_reached` facts list
#pragma once

#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <cstdint>

#include "clang/AST/GlobalDecl.h"
#include "clang/Basic/CodeGenOptions.h"
#include "clang/CodeGen/ModuleBuilder.h"
#include "clang/Lex/PreprocessorOptions.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/SemaConsumer.h"
#include "clang/Sema/Template.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Regex.h"
#include "llvm/Transforms/Utils/Local.h"

namespace
{

// ---- What belongs to the HAL ---------------------------------------------------------------
bool isHalFile(llvm::StringRef file)
{
    // `llk_lib/hal/../x.h` is not a HAL header.
    llvm::SmallString<256> path(file);
    llvm::sys::path::remove_dots(path, true);
    return path.str().contains(HalDir);
}

bool isHalName(llvm::StringRef name)
{
    return name.starts_with(HalNs + "::") || name.starts_with(HelperNs + "::");
}

// The template that a dependent class is an instance of.
const NamedDecl *templateOf(QualType T)
{
    const auto *S = T.getNonReferenceType().getCanonicalType()->getAs<TemplateSpecializationType>();
    return S ? S->getTemplateName().getAsTemplateDecl() : nullptr;
}

// The qualified name of a class, or of the template of a dependent one.
std::string typeName(QualType T)
{
    const NamedDecl *D = T.isNull() ? nullptr : templateOf(T);
    if (!T.isNull() && !D)
    {
        D = T.getNonReferenceType()->getAsCXXRecordDecl();
    }
    return D ? D->getQualifiedNameAsString() : "";
}

// What a call refers to. An overload set is named by its first candidate, which shares the
// name with the others; a member of a dependent type by the type.
std::string calledName(const CallExpr *CE)
{
    if (const FunctionDecl *FD = CE->getDirectCallee())
    {
        return FD->getQualifiedNameAsString();
    }
    const Expr *E = CE->getCallee()->IgnoreParenImpCasts();
    if (const auto *O = dyn_cast<OverloadExpr>(E))
    {
        return O->decls_begin() != O->decls_end() ? (*O->decls_begin())->getUnderlyingDecl()->getQualifiedNameAsString() : "";
    }
    if (const auto *M = dyn_cast<CXXDependentScopeMemberExpr>(E))
    {
        return typeName(M->getBaseType()) + "::" + M->getMember().getAsString();
    }
    if (const auto *D = dyn_cast<DependentScopeDeclRefExpr>(E))
    {
        const Type *T = D->getQualifier() ? D->getQualifier()->getAsType() : nullptr;
        return typeName(T ? QualType(T, 0) : QualType()) + "::" + D->getDeclName().getAsString();
    }
    const auto *D = E->getReferencedDeclOfCallee(); // a pointer
    return D && isa<NamedDecl>(D) ? cast<NamedDecl>(D)->getQualifiedNameAsString() : "";
}

// A class of the HAL whose objects do something when they are made or destroyed.
bool isActiveHalClass(QualType T)
{
    if (!isHalName(typeName(T)))
    {
        return false;
    }
    std::vector<const CXXRecordDecl *> classes {T->getAsCXXRecordDecl()};
    if (const auto *Tmpl = dyn_cast_or_null<ClassTemplateDecl>(templateOf(T)))
    {
        llvm::SmallVector<ClassTemplatePartialSpecializationDecl *, 4> partial;
        const_cast<ClassTemplateDecl *>(Tmpl)->getPartialSpecializations(partial);
        classes = {Tmpl->getTemplatedDecl()};
        classes.insert(classes.end(), partial.begin(), partial.end());
    }
    return llvm::any_of(
        classes,
        [](const CXXRecordDecl *RD)
        {
            RD = RD ? RD->getDefinition() : nullptr;
            return RD && ((RD->getDestructor() && RD->getDestructor()->isUserProvided()) ||
                          llvm::any_of(RD->ctors(), [](const CXXConstructorDecl *C) { return C->isUserProvided() && !C->isConstexpr(); }));
        });
}

// ---- Values in the IR ------------------------------------------------------------------
struct Linear
{
    std::uint32_t c = 0;
    std::vector<std::pair<std::string, std::uint32_t>> t; // name, the bits it can set

    bool operator<(const Linear &o) const
    {
        return std::tie(c, t) < std::tie(o.c, o.t);
    }
};

using Linears = std::set<Linear>; // what a value can be

// Reads the 32-bit values that reach one instruction.
class Reader
{
    static constexpr std::size_t MAX_CHOICES = 64;
    static constexpr unsigned MAX_DEPTH      = 24;

    const llvm::DataLayout &DL;
    llvm::AssumptionCache &AC;
    const llvm::DominatorTree &DT;
    const llvm::Instruction *At;

    // The arguments and variables `V` is computed from.
    static void sources(const llvm::Value *V, std::set<std::string> &out, unsigned depth)
    {
        const auto *L = dyn_cast<llvm::LoadInst>(V);
        if (const auto *G = L ? dyn_cast<llvm::GEPOperator>(L->getPointerOperand()) : nullptr; G && isa<llvm::GlobalValue>(G->getPointerOperand()))
        {
            // An element of a global array: which one matters (mailbox_base[1]).
            llvm::APInt at(32, 0);
            const bool known = G->accumulateConstantOffset(L->getModule()->getDataLayout(), at);
            out.insert(llvm::demangle(G->getPointerOperand()->getName().str()) + "[" + (known ? std::to_string(at.getZExtValue()) : "?") + "]");
        }
        else if (L && L->isVolatile())
        {
            out.insert("read back");
        }
        else if (isa<llvm::Argument>(V) || isa<llvm::GlobalValue>(V))
        {
            // A class passed by value has a parameter named `x.coerce`.
            out.insert(llvm::demangle(V->getName().split(".coerce").first.str()));
        }
        else if (const auto *U = dyn_cast<llvm::User>(V); U && depth && (!isa<llvm::CallBase>(V)) && !(L && isa<llvm::AllocaInst>(L->getPointerOperand())))
        {
            llvm::for_each(U->operands(), [&](const llvm::Use &O) { sources(O.get(), out, depth - 1); });
        }
    }

    llvm::KnownBits knownBits(const llvm::Value *V) const
    {
        return llvm::computeKnownBits(V, DL, 0, &AC, At, &DT).zextOrTrunc(32);
    }

    Linears unknown(const llvm::Value *V) const
    {
        std::set<std::string> names;
        sources(V, names, 8);
        const std::string name = names.empty() || names.size() > 3 ? "a run-time value" : llvm::join(names, " and ");
        std::uint32_t one = 0, maybe = ~0u;
        if (V->getType()->isIntegerTy())
        {
            const llvm::KnownBits K = knownBits(V);
            one                     = K.One.getZExtValue();
            maybe                   = (~(K.Zero | K.One)).getZExtValue();
        }
        if (llvm::popcount(maybe) == 1)
        {
            return {Linear {one, {}}, Linear {one | maybe, {}}};
        }
        return {Linear {one, {{name, maybe}}}};
    }

    static Linears sum(const Linears &a, const Linears &b, bool isOr = false)
    {
        Linears out;
        for (const Linear &x : a)
        {
            for (Linear y : b)
            {
                y.c = isOr ? y.c | x.c : y.c + x.c;
                y.t.insert(y.t.end(), x.t.begin(), x.t.end());
                llvm::sort(y.t);
                out.insert(std::move(y));
            }
        }
        return out;
    }

    // `f` applied to the bits of each value.
    template <typename F>
    static Linears bits(const Linears &a, F f)
    {
        Linears out;
        for (Linear x : a)
        {
            x.c = f(x.c);
            llvm::for_each(x.t, [&](auto &term) { term.second = f(term.second); });
            llvm::erase_if(x.t, [](const auto &term) { return !term.second; });
            out.insert(std::move(x));
        }
        return out;
    }

    Linears operation(const llvm::Operator *O, unsigned depth) const
    {
        const auto operand = [&](unsigned i) { return read(O->getOperand(i), depth + 1); };
        // A value wider than 32 bits is only read whole.
        if (O->getType()->isIntegerTy() && O->getType()->getIntegerBitWidth() > 32)
        {
            return unknown(O);
        }
        const auto *C    = O->getNumOperands() == 2 ? dyn_cast<llvm::ConstantInt>(O->getOperand(1)) : nullptr;
        const unsigned n = C ? C->getValue().zextOrTrunc(32).getZExtValue() : 0;
        switch (O->getOpcode())
        {
            case llvm::Instruction::Select:
            {
                Linears out = operand(1);
                out.merge(operand(2));
                return out;
            }
            case llvm::Instruction::PHI:
            {
                Linears out;
                for (unsigned i = 0; i < O->getNumOperands(); ++i)
                {
                    out.merge(operand(i));
                }
                return out;
            }
            case llvm::Instruction::Or:
                return sum(operand(0), operand(1), true);
            case llvm::Instruction::Add:
            {
                // `count - 1` is one unknown: its constant is not a part of the word.
                Linears out = sum(operand(0), operand(1));
                return llvm::any_of(out, [](const Linear &l) { return !l.t.empty() && l.c >> 31 && l.c >> 24 == 0xff; }) ? unknown(O) : out;
            }
            case llvm::Instruction::Shl:
                return C ? bits(operand(0), [n](std::uint32_t x) { return x << n; }) : unknown(O);
            case llvm::Instruction::LShr:
                return C ? bits(operand(0), [n](std::uint32_t x) { return x >> n; }) : unknown(O);
            case llvm::Instruction::And:
                return C ? bits(operand(0), [n](std::uint32_t x) { return x & n; }) : unknown(O);
            case llvm::Instruction::Trunc:
            {
                const std::uint32_t mask = llvm::maskTrailingOnes<std::uint32_t>(O->getType()->getIntegerBitWidth());
                return bits(operand(0), [mask](std::uint32_t x) { return x & mask; });
            }
            case llvm::Instruction::ZExt:
            case llvm::Instruction::Freeze:
            case llvm::Instruction::IntToPtr:
            case llvm::Instruction::PtrToInt:
                return operand(0);
            case llvm::Instruction::GetElementPtr:
            {
#if LLVM_VERSION_MAJOR >= 20
                llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> scaled;
#else
                llvm::MapVector<llvm::Value *, llvm::APInt> scaled;
#endif
                llvm::APInt fixed(32, 0);
                Linears out = operand(0);
                if (!cast<llvm::GEPOperator>(O)->collectOffset(DL, 32, scaled, fixed))
                {
                    return unknown(O);
                }
                for (const auto &[V, scale] : scaled)
                {
                    const std::uint32_t by = scale.getZExtValue();
                    out                    = sum(out, bits(read(V, depth + 1), [by](std::uint32_t x) { return x * by; }));
                }
                return sum(out, {Linear {static_cast<std::uint32_t>(fixed.getZExtValue()), {}}});
            }
            default:
                return unknown(O);
        }
    }

public:
    Reader(const llvm::Instruction &I, llvm::FunctionAnalysisManager &FAM) :
        DL(I.getModule()->getDataLayout()),
        AC(FAM.getResult<llvm::AssumptionAnalysis>(*const_cast<llvm::Function *>(I.getFunction()))),
        DT(FAM.getResult<llvm::DominatorTreeAnalysis>(*const_cast<llvm::Function *>(I.getFunction()))),
        At(&I)
    {
    }

    Linears read(const llvm::Value *V, unsigned depth = 0) const
    {
        if (const auto *C = dyn_cast<llvm::ConstantInt>(V))
        {
            return {Linear {static_cast<std::uint32_t>(C->getValue().zextOrTrunc(32).getZExtValue()), {}}};
        }
        if (isa<llvm::ConstantPointerNull>(V))
        {
            return {Linear {}};
        }
        if (const auto *L = dyn_cast<llvm::LoadInst>(V))
        {
            // Any element of a constant table.
            const auto *G       = dyn_cast<llvm::GlobalVariable>(llvm::getUnderlyingObject(L->getPointerOperand()));
            const unsigned size = DL.getTypeAllocSize(V->getType());
            Linears table;
            for (unsigned at = 0; G && G->isConstant() && G->hasInitializer() && at + size <= DL.getTypeAllocSize(G->getValueType()); at += size)
            {
                const auto *C = llvm::ConstantFoldLoadFromConst(const_cast<llvm::Constant *>(G->getInitializer()), V->getType(), llvm::APInt(32, at), DL);
                table.merge(C ? read(C, MAX_DEPTH) : unknown(V));
            }
            return table.empty() ? unknown(V) : table;
        }
        if (const auto *X = dyn_cast<llvm::ExtractValueInst>(V))
        {
            const llvm::Value *Member = llvm::FindInsertedValue(const_cast<llvm::Value *>(X->getAggregateOperand()), X->getIndices());
            return Member && Member != V ? read(Member, depth + 1) : unknown(V);
        }
        const auto *O = dyn_cast<llvm::Operator>(V);
        Linears out   = O && depth < MAX_DEPTH ? operation(O, depth) : unknown(V);
        if (out.size() > MAX_CHOICES)
        {
            out = unknown(V);
        }
        // What is known of the whole (an assert on it) also bounds its parts.
        const std::uint32_t maybe = V->getType()->isIntegerTy() ? ~knownBits(V).Zero.getZExtValue() : ~0u;
        Linears bounded;
        for (Linear l : out)
        {
            llvm::for_each(l.t, [maybe](auto &term) { term.second &= maybe; });
            llvm::erase_if(l.t, [](const auto &term) { return !term.second; });
            bounded.insert(std::move(l));
        }
        return bounded;
    }

    llvm::json::Array json(const llvm::Value *V) const
    {
        llvm::json::Array out;
        for (const Linear &l : read(V))
        {
            llvm::json::Object o {{"v", l.c}};
            llvm::json::Array t;
            for (const auto &[name, mask] : l.t)
            {
                t.push_back(llvm::json::Array {name, mask});
            }
            if (!t.empty())
            {
                o["t"] = std::move(t);
            }
            out.push_back(std::move(o));
        }
        return out;
    }
};

// ---- The instances of a function -----------------------------------------------------------
struct Instance
{
    FunctionDecl *fn = nullptr;
    std::vector<TemplateArgument> args;
    std::string open;   // the open parameters' values
    bool probe = false; // only shows what depends on an open parameter
};

class HalEffects
{
    static constexpr std::size_t MAX_INSTANCES = 512;
    // Values for an integer parameter that nothing in the parsed code instantiates.
    static constexpr int SAMPLES[] = {0, 1, 4, 16, 2, 3, 8};

    State &S;
    Sema &Sem;
    ASTContext &Ctx;

    // Do the values listed for `T` include every value it takes? Not for an integer, nor for an
    // enum of flags, which takes combinations too: all its values are made of its single bits,
    // and they are not simply 0, 1, 2, ...
    static bool isClosed(QualType T)
    {
        const auto *E = T->getAs<EnumType>();
        if (!E)
        {
            return T->isBooleanType();
        }
        std::set<std::int64_t> values;
        for (const EnumConstantDecl *C : E->getDecl()->getDefinition()->enumerators())
        {
            values.insert(C->getInitVal().getExtValue());
        }
        std::int64_t bits = 0;
        llvm::for_each(values, [&](std::int64_t v) { bits |= v > 0 && llvm::isPowerOf2_64(v) ? v : 0; });
        return *values.rbegin() - *values.begin() < static_cast<std::int64_t>(values.size()) ||
               llvm::any_of(values, [bits](std::int64_t v) { return v & ~bits; });
    }

    static const TemplateParameterList *classParams(const FunctionDecl *P)
    {
        const auto *RD = dyn_cast<CXXRecordDecl>(P->getDeclContext());
        const auto *CT = RD ? RD->getDescribedClassTemplate() : nullptr;
        return CT ? CT->getTemplateParameters() : nullptr;
    }

    static const TemplateParameterList *functionParams(const FunctionDecl *P)
    {
        const auto *FT = P->getDescribedFunctionTemplate();
        return FT ? FT->getTemplateParameters() : nullptr;
    }

    std::vector<TemplateArgument> valuesOf(QualType T, std::size_t samples)
    {
        std::set<std::int64_t> values; // enumerators can share one
        if (const auto *E = T->getAs<EnumType>())
        {
            for (const EnumConstantDecl *C : E->getDecl()->getDefinition()->enumerators())
            {
                values.insert(C->getInitVal().getExtValue());
            }
        }
        else
        {
            values.insert(std::begin(SAMPLES), std::begin(SAMPLES) + (T->isBooleanType() ? 2 : samples));
        }
        std::vector<TemplateArgument> out;
        for (std::int64_t v : values)
        {
            out.emplace_back(Ctx, Ctx.MakeIntValue(v, T), Ctx.getCanonicalType(T));
        }
        return out;
    }

    // The argument lists to try for `L`, each after `prefix` (the open parameters so far).
    // `used` are those the parsed code has; they give the values of the open parameters. With
    // `near`, only probes: with one of these values for each integer parameter in turn.
    std::vector<Instance> arguments(
        const TemplateParameterList *L, const std::set<const TemplateArgumentList *> &used, const std::string &prefix, const std::set<std::int64_t> &near)
    {
        std::vector<QualType> types;
        for (const NamedDecl *P : *L)
        {
            types.push_back(cast<NonTypeTemplateParmDecl>(P)->getType().getUnqualifiedType());
        }
        const auto show = [&](const TemplateArgument &A)
        {
            std::string s;
            llvm::raw_string_ostream os(s);
            A.print(PrintingPolicy(*S.LO), os, false);
            return s;
        };
        std::map<std::string, Instance> seeds; // by the values of the open parameters
        for (const TemplateArgumentList *A : used)
        {
            Instance I {nullptr, A->asArray().vec(), prefix};
            for (unsigned p = 0; p < types.size(); ++p)
            {
                I.open += isClosed(types[p]) ? "" : (I.open.empty() ? "" : ", ") + L->getParam(p)->getNameAsString() + " = " + show(I.args[p]);
            }
            seeds.emplace(I.open, I);
        }
        std::vector<Instance> out;
        for (const auto &[open, I] : seeds)
        {
            if (near.empty())
            {
                out.push_back(I);
            }
            // Code outside the parsed files may use other values: try one for each parameter.
            for (unsigned p = 0; p < types.size(); ++p)
            {
                std::vector<TemplateArgument> values;
                for (std::int64_t v : near)
                {
                    values.emplace_back(Ctx, Ctx.MakeIntValue(v, types[p]), Ctx.getCanonicalType(types[p]));
                }
                if (near.empty())
                {
                    // Not 0 if possible: it is often a count.
                    values = valuesOf(types[p], 5);
                    llvm::erase_if(values, [&](const TemplateArgument &v) { return v.structurallyEquals(I.args[p]); });
                    values = {values[std::min<std::size_t>(1, values.size() - 1)]};
                }
                if (isClosed(types[p]) || (!near.empty() && !types[p]->isIntegerType()))
                {
                    continue;
                }
                for (const TemplateArgument &v : values)
                {
                    Instance other = I;
                    other.probe    = true;
                    other.args[p]  = v;
                    other.open     = prefix;
                    for (unsigned q = 0; q < types.size(); ++q)
                    {
                        other.open +=
                            isClosed(types[q]) ? "" : (other.open.empty() ? "" : ", ") + L->getParam(q)->getNameAsString() + " = " + show(other.args[q]);
                    }
                    out.push_back(std::move(other));
                }
            }
        }
        if (!near.empty())
        {
            return out;
        }
        const bool sample = out.empty();
        if (sample)
        {
            out.push_back({nullptr, std::vector<TemplateArgument>(types.size()), prefix});
        }
        // As many samples of each integer parameter as the limit allows.
        std::size_t samples = std::size(SAMPLES);
        const auto total    = [&]
        {
            return std::accumulate(
                types.begin(), types.end(), out.size(), [&](std::size_t n, QualType T) { return isClosed(T) || sample ? n * valuesOf(T, samples).size() : n; });
        };
        while (samples > 2 && total() > MAX_INSTANCES)
        {
            --samples;
        }
        for (unsigned p = 0; p < types.size(); ++p)
        {
            if (!sample && !isClosed(types[p]))
            {
                continue;
            }
            const std::vector<TemplateArgument> values = valuesOf(types[p], samples);
            // Over the limit each instance gets one value, picked by a hash. Not every value
            // meets all the others then, so the parameter counts as open.
            const bool product = out.size() * values.size() <= MAX_INSTANCES;
            std::vector<Instance> next;
            for (std::size_t i = 0; i < out.size(); ++i)
            {
                for (std::size_t v = 0; v < (product ? values.size() : 1); ++v)
                {
                    Instance I = out[i];
                    I.args[p]  = values[(product ? v : ((i + 1) * 2654435761u + p * 40503u) >> 16) % values.size()];
                    I.open += isClosed(types[p]) && product ? "" : (I.open.empty() ? "" : ", ") + L->getParam(p)->getNameAsString() + " = " + show(I.args[p]);
                    next.push_back(std::move(I));
                }
            }
            out = std::move(next);
        }
        return out;
    }

    // A template over types, packs, objects or `auto`.
    static bool isGeneric(const FunctionDecl *P)
    {
        for (const TemplateParameterList *TL : {classParams(P), functionParams(P)})
        {
            for (const NamedDecl *D : TL ? TL->asArray() : llvm::ArrayRef<const NamedDecl *>())
            {
                const auto *N = dyn_cast<NonTypeTemplateParmDecl>(D);
                if (!N || N->isParameterPack() || !N->getType()->isIntegralOrEnumerationType())
                {
                    return true;
                }
            }
        }
        return false;
    }

    // The instances of `P` clang can make; `P` itself when it is not a template.
    // With `sample`, those of the parsed code are not enough: try others.
    std::vector<Instance> instances(FunctionDecl *P, bool sample, const std::set<std::int64_t> &near = {})
    {
        const TemplateParameterList *CL = classParams(P);
        const SourceLocation L          = P->getLocation();
        std::vector<Instance> members {{P, {}, ""}}, out;
        if (CL)
        {
            ClassTemplateDecl *CT = cast<CXXRecordDecl>(P->getDeclContext())->getDescribedClassTemplate();
            std::set<const TemplateArgumentList *> used;
            for (const auto *Spec : CT->specializations())
            {
                used.insert(&Spec->getTemplateArgs());
            }
            members.clear();
            for (const Instance &I : arguments(CL, sample ? std::set<const TemplateArgumentList *>() : used, "", {}))
            {
                TemplateArgumentListInfo Info(L, L);
                for (const TemplateArgument &A : I.args)
                {
                    Info.addArgument(Sem.getTrivialTemplateArgumentLoc(A, A.getIntegralType(), L));
                }
                const QualType T = Sem.CheckTemplateIdType(TemplateName(CT), L, Info);
                if (T.isNull() || !Sem.isCompleteType(L, T))
                {
                    continue;
                }
                for (Decl *D : T->getAsCXXRecordDecl()->decls())
                {
                    auto *MT = dyn_cast<FunctionTemplateDecl>(D);
                    auto *M  = MT ? MT->getTemplatedDecl() : dyn_cast<FunctionDecl>(D);
                    if (M && M->getLocation() == L)
                    {
                        members.push_back({M, {}, I.open, I.probe});
                    }
                }
            }
        }
        for (const Instance &M : members)
        {
            FunctionTemplateDecl *MT = M.fn->getDescribedFunctionTemplate();
            if (!MT)
            {
                out.push_back(M);
                continue;
            }
            std::set<const TemplateArgumentList *> used;
            for (const FunctionDecl *Spec : MT->specializations())
            {
                used.insert(Spec->getTemplateSpecializationArgs());
            }
            for (Instance &I : arguments(MT->getTemplateParameters(), sample ? std::set<const TemplateArgumentList *>() : used, M.open, near))
            {
                I.probe = I.probe || M.probe;
                I.fn    = Sem.InstantiateFunctionDeclaration(MT, TemplateArgumentList::CreateCopy(Ctx, I.args), L);
                if (I.fn && !I.fn->isInvalidDecl())
                {
                    out.push_back(std::move(I));
                }
            }
        }
        return out;
    }

    // ---- What can be compiled --------------------------------------------------------------
    enum class Code
    {
        Good,
        Broken,  // clang cannot parse its source
        Rejected // its source is fine, but the compiler rejects this instance
    };

    std::map<const FunctionDecl *, Code> verdict;
    std::set<const VarDecl *> globals; // used by the functions in `verdict`

    static bool hasError(const Stmt *St)
    {
        const auto *E = dyn_cast_or_null<Expr>(St);
        const auto *D = dyn_cast_or_null<DeclStmt>(St);
        return St && ((E && E->containsErrors()) || (D && llvm::any_of(D->decls(), [](const Decl *X) { return X->isInvalidDecl(); })) ||
                      llvm::any_of(St->children(), hasError));
    }

    // clang can also drop a statement with an error and leave no trace of it in the body. In LLK
    // code Visitor::listLostUses finds what was in it; a HAL function cannot be relied on then.
    bool isBroken(const FunctionDecl *Def) const
    {
        const SourceRange R(S.SM->getExpansionLoc(Def->getBeginLoc()), S.SM->getExpansionLoc(Def->getEndLoc()));
        return hasError(Def->getBody()) || (isHalFile(S.SM->getFilename(R.getBegin())) &&
                                            llvm::any_of(S.errors, [&](SourceLocation E) { return S.SM->isPointWithin(E, R.getBegin(), R.getEnd()); }));
    }

    // Call `f` for every function and global that `St` uses, and `place` for where it calls,
    // makes or compares something. Stops, and returns false, when `f` does.
    template <typename F, typename C>
    static bool uses(const Stmt *St, F f, C place)
    {
        if (!St)
        {
            return true;
        }
        std::vector<const ValueDecl *> used;
        const Stmt *more   = nullptr;
        const auto destroy = [&](QualType T)
        {
            const auto *RD = T->getBaseElementTypeUnsafe()->getAsCXXRecordDecl();
            used.push_back(RD && RD->hasDefinition() ? RD->getDestructor() : nullptr);
        };
        if (const auto *R = dyn_cast<DeclRefExpr>(St))
        {
            used.push_back(R->getDecl());
        }
        else if (const auto *M = dyn_cast<MemberExpr>(St))
        {
            used.push_back(M->getMemberDecl());
        }
        else if (const auto *K = dyn_cast<CXXConstructExpr>(St))
        {
            used.push_back(K->getConstructor());
        }
        else if (const auto *B = dyn_cast<CXXBindTemporaryExpr>(St))
        {
            destroy(B->getType());
        }
        else if (const auto *L = dyn_cast<LambdaExpr>(St))
        {
            used.push_back(L->isGenericLambda() ? nullptr : L->getCallOperator());
        }
        else if (const auto *A = dyn_cast<CXXDefaultArgExpr>(St))
        {
            more = A->getExpr();
        }
        else if (const auto *I = dyn_cast<CXXDefaultInitExpr>(St))
        {
            more = I->getExpr();
        }
        else if (const auto *D = dyn_cast<DeclStmt>(St))
        {
            for (const Decl *X : D->decls())
            {
                if (const auto *V = dyn_cast<VarDecl>(X); V && !V->getType()->isReferenceType())
                {
                    destroy(V->getType());
                    place(St, V->getBeginLoc());
                }
            }
        }
        const auto *Compare = dyn_cast<BinaryOperator>(St);
        if (isa<CallExpr>(St) || isa<CXXConstructExpr>(St) || (Compare && Compare->isComparisonOp()) || St->getBeginLoc().isMacroID())
        {
            place(St, St->getBeginLoc());
        }
        return llvm::all_of(used, [&](const ValueDecl *D) { return !D || f(D); }) && uses(more, f, place) &&
               llvm::all_of(St->children(), [&](const Stmt *X) { return uses(X, f, place); });
    }

    template <typename F, typename C>
    static bool uses(const FunctionDecl *Def, F f, C place)
    {
        const auto *Ctor = dyn_cast<CXXConstructorDecl>(Def);
        return uses(Def->getBody(), f, place) &&
               (!Ctor || llvm::all_of(Ctor->inits(), [&](const CXXCtorInitializer *I) { return uses(I->getInit(), f, place); }));
    }

    // Instantiate what a use of `D` needs. False if the compiler rejects it.
    bool instantiate(const ValueDecl *D)
    {
        const auto again = [this](const ValueDecl *X) { return instantiate(X); };
        const auto *V    = dyn_cast<VarDecl>(D);
        if (V && V->hasGlobalStorage() && !V->isStaticLocal() && !hasError(V->getInit()) && globals.insert(V).second)
        {
            return uses(V->getInit(), again, [](const Stmt *, SourceLocation) {});
        }
        const auto *F = dyn_cast<FunctionDecl>(D);
        return !F || check(const_cast<FunctionDecl *>(F)) != Code::Rejected;
    }

    // The calls in LLK source that `FD` contains or leads to: they were compiled.
    std::set<std::tuple<std::string, unsigned, unsigned>> reached; // file, offset, line
    std::set<const FunctionDecl *> walked;

    void reach(const FunctionDecl *FD)
    {
        const FunctionDecl *Def = nullptr;
        if (FD->isDefined(Def) && Def->hasBody() && walked.insert(Def).second)
        {
            uses(
                Def,
                [this](const ValueDecl *D)
                {
                    if (const auto *F = dyn_cast<FunctionDecl>(D))
                    {
                        reach(F);
                    }
                    return true;
                },
                [this](const Stmt *, SourceLocation L)
                {
                    // In a macro: the place in its definition and that of its use.
                    for (SourceLocation At : {S.SM->getSpellingLoc(L), S.SM->getExpansionLoc(L)})
                    {
                        std::string file;
                        unsigned line, off;
                        if (inScope(S, At, file, line, off))
                        {
                            reached.emplace(file, off, line);
                        }
                    }
                });
        }
    }

    // The constants that HAL code called by `FD` compares a template argument with: near them it
    // can do something else.
    void hints(const FunctionDecl *FD, std::set<const FunctionDecl *> &seen, std::set<std::int64_t> &out)
    {
        const FunctionDecl *Def = nullptr;
        if (!FD->isDefined(Def) || !Def->hasBody() || !seen.insert(Def).second)
        {
            return;
        }
        const std::function<bool(const Stmt *)> fromArgument = [&](const Stmt *St)
        { return St && (isa<SubstNonTypeTemplateParmExpr>(St) || llvm::any_of(St->children(), fromArgument)); };
        uses(
            Def,
            [&](const ValueDecl *D)
            {
                if (const auto *F = dyn_cast<FunctionDecl>(D))
                {
                    hints(F, seen, out);
                }
                return true;
            },
            [&](const Stmt *St, SourceLocation L)
            {
                const auto *B = dyn_cast<BinaryOperator>(St);
                if (!B || !isHalFile(S.SM->getFilename(S.SM->getSpellingLoc(L))))
                {
                    return;
                }
                for (const auto &[X, Constant] : {std::pair(B->getLHS(), B->getRHS()), std::pair(B->getRHS(), B->getLHS())})
                {
                    Expr::EvalResult R;
                    if (fromArgument(X) && !fromArgument(Constant) && !X->IgnoreParenImpCasts()->getType()->isEnumeralType() && Constant->EvaluateAsInt(R, Ctx))
                    {
                        const std::int64_t c = R.Val.getInt().getExtValue();
                        out.insert({c, c + 1});
                        out.insert(c > 0 ? c - 1 : c);
                    }
                }
            });
    }

    // Instantiate `FD` and all that it calls. A called function that is Broken (an SFPU
    // function, see run.sh) loses its body: the call stays, as a call of something unknown.
    Code check(FunctionDecl *FD)
    {
        auto [it, fresh] = verdict.try_emplace(FD, Code::Good);
        if (!fresh || FD->isDependentContext())
        {
            return it->second;
        }
        const FunctionDecl *Pattern = FD->getTemplateInstantiationPattern(), *Def = nullptr;
        const unsigned before      = Ctx.getDiagnostics().getClient()->getNumErrors();
        const FunctionDecl *Source = nullptr;
        if (Pattern && Pattern->hasBody(Source) && isBroken(Source))
        {
            return verdict[FD] = Code::Broken;
        }
        if (!FD->isDefined(Def) && Pattern)
        {
            Sem.InstantiateFunctionDefinition(FD->getLocation(), FD, false, true, true);
            FD->isDefined(Def);
        }
        Code c = FD->isInvalidDecl() || Ctx.getDiagnostics().getClient()->getNumErrors() != before ? Code::Rejected : Code::Good;
        if (c == Code::Good && Def && (Pattern ? hasError(Def->getBody()) : isBroken(Def)))
        {
            c = Pattern ? Code::Rejected : Code::Broken;
        }
        if (c == Code::Good && Def && !uses(Def, [this](const ValueDecl *D) { return instantiate(D); }, [](const Stmt *, SourceLocation) {}))
        {
            c = Code::Rejected;
        }
        if (c == Code::Broken && Def)
        {
            const_cast<FunctionDecl *>(Def)->setBody(nullptr);
        }
        return verdict[FD] = c;
    }

    // ---- The effects in the IR -------------------------------------------------------------
    // The places in LLK source that led to `I`, innermost first. The last member tells whether
    // the HAL is what runs there: `behind` for `I` itself.
    llvm::json::Array sites(const llvm::Instruction &I, bool behind)
    {
        llvm::json::Array out;
        for (const llvm::DILocation *L = I.getDebugLoc(); L; L = L->getInlinedAt())
        {
            std::string file = L->getFilename().str();
            if (!llvm::sys::path::is_absolute(file))
            {
                file = (L->getDirectory() + "/" + file).str();
            }
            if (isHalFile(file))
            {
                behind = true;
            }
            else if (llvm::StringRef(file).contains(PathFilter))
            {
                const auto FE           = S.SM->getFileManager().getOptionalFileRef(file);
                const SourceLocation At = FE ? S.SM->translateFileLineCol(&FE->getFileEntry(), L->getLine(), std::max(1u, L->getColumn())) : SourceLocation();
                const unsigned off      = S.SM->getFileOffset(At);
                behind                  = behind || S.halMacros.count({file, off});
                const bool same         = S.SM->isInMainFile(At) && At.isValid();
                out.push_back(llvm::json::Array {same ? "" : file, L->getLine(), off, L->getScope()->getSubprogram()->getName().str(), behind});
                behind = false;
            }
        }
        return out;
    }

    static bool ranThroughHal(const llvm::json::Array &at)
    {
        return llvm::any_of(at, [](const llvm::json::Value &frame) { return (*frame.getAsArray())[4] == llvm::json::Value(true); });
    }

    // The accesses of an asm statement: lw/sw are one, and some instructions do nothing the
    // checks know of. Anything else is opaque.
    template <typename F>
    static void readAsm(const llvm::CallBase &C, const llvm::InlineAsm &A, F effect)
    {
        static const llvm::Regex Access("^([sl])[bhw]u? +\\$([0-9]+), *\\(\\$([0-9]+)\\)$");
        static const llvm::Regex Harmless("^(and|andi|or|mv|li|nop|fence|csr[a-z]*)( .*)?$");
        unsigned outputs = 0;
        std::vector<int> tied; // operand number -> the argument that holds its value
        const auto constraints = A.ParseConstraints();
        for (const auto &K : constraints)
        {
            outputs += K.Type == llvm::InlineAsm::isOutput;
        }
        const auto argument = [&](llvm::StringRef number) -> const llvm::Value *
        {
            unsigned n = 0;
            number.getAsInteger(10, n);
            unsigned arg = 0;
            for (unsigned i = outputs; i < constraints.size() && arg < C.arg_size(); ++i, ++arg)
            {
                if (i == n || (n < outputs && llvm::is_contained(constraints[i].Codes, std::to_string(n))))
                {
                    return C.getArgOperand(arg);
                }
            }
            return nullptr;
        };
        llvm::SmallVector<llvm::StringRef, 4> lines, m;
        std::string code = A.getAsmString();
        std::replace(code.begin(), code.end(), ';', '\n');
        llvm::StringRef(code).split(lines, '\n', -1, false);
        for (llvm::StringRef line : lines)
        {
            line = line.trim();
            if (Access.match(line, &m) && argument(m[3]))
            {
                effect(m[1] == "s" ? "store" : "load", argument(m[3]), m[1] == "s" ? argument(m[2]) : nullptr, "");
            }
            else if (!Harmless.match(line))
            {
                effect("opaque", nullptr, nullptr, "asm: " + line.str());
            }
        }
    }

    // Mark each HAL call in LLK code, so that one that is never made, for these arguments, can be
    // told from one that does nothing.
    static constexpr char MARKER[] = "llk_audit_hal_call";

    void markCalls(llvm::Module &M, CodeGenerator &CG)
    {
        std::vector<llvm::CallBase *> calls;
        for (llvm::Function &F : M)
        {
            for (llvm::Instruction &I : llvm::instructions(F))
            {
                auto *C                   = dyn_cast<llvm::CallBase>(&I);
                const auto *Callee        = C ? C->getCalledFunction() : nullptr;
                const Decl *D             = Callee ? CG.GetDeclForMangledName(Callee->getName()) : nullptr;
                const llvm::DILocation *L = I.getDebugLoc();
                if (D && L && isHalFile(S.SM->getFilename(S.SM->getSpellingLoc(D->getLocation()))) && !isHalFile(L->getFilename()))
                {
                    calls.push_back(C);
                }
            }
        }
        const llvm::FunctionCallee Marker = M.getOrInsertFunction(MARKER, llvm::Type::getVoidTy(M.getContext()));
        for (llvm::CallBase *C : calls)
        {
            auto *Mark = llvm::CallInst::Create(Marker, "", C);
            Mark->setDebugLoc(C->getDebugLoc());
            Mark->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly());
            Mark->addFnAttr(llvm::Attribute::NoUnwind);
            Mark->addFnAttr(llvm::Attribute::WillReturn);
        }
    }

    // Is what a call that was not inlined does decided by the HAL? Its own function can be one
    // of the HAL's without a body here, or one that is only seen in its callers. A run-time
    // pointer can point to anything.
    bool decidedByHal(const llvm::Function *Callee, CodeGenerator &CG)
    {
        const auto *D = Callee ? dyn_cast_or_null<FunctionDecl>(CG.GetDeclForMangledName(Callee->getName())) : nullptr;
        if (!Callee || !D)
        {
            return !Callee;
        }
        const FunctionDecl *P = D->getTemplateInstantiationPattern() ? D->getTemplateInstantiationPattern() : D;
        return isHalFile(S.SM->getFilename(S.SM->getSpellingLoc(P->getLocation()))) ||
               llvm::StringRef(P->getQualifiedNameAsString()).starts_with(HalNs + "::") || (isGeneric(P) && !Callee->isDeclaration());
    }

    llvm::json::Array effects(const llvm::Function &F, llvm::FunctionAnalysisManager &FAM, CodeGenerator &CG)
    {
        llvm::json::Array out;
        for (const llvm::Instruction &I : llvm::instructions(F))
        {
            // `device`: only an effect when the address is not that of ordinary memory.
            const auto effect =
                [&](const char *k, const llvm::Value *addr, const llvm::Value *value, const std::string &text, bool behind = false, bool device = false)
            {
                const llvm::Value *object = addr ? llvm::getUnderlyingObject(addr) : nullptr;
                const auto *Result        = dyn_cast_or_null<llvm::Argument>(object);
                llvm::json::Array at      = sites(I, behind);
                if (object && (isa<llvm::AllocaInst>(object) ||
                               (device && (!ranThroughHal(at) || isa<llvm::GlobalVariable>(object) || (Result && Result->hasStructRetAttr())))))
                {
                    return;
                }
                const Reader R(I, FAM);
                llvm::json::Object e {{"k", k}, {"at", std::move(at)}};
                if (addr)
                {
                    e["addr"] = R.json(addr);
                }
                if (value)
                {
                    e["value"] = R.json(value);
                }
                if (!text.empty())
                {
                    e["text"] = text;
                }
                out.push_back(std::move(e));
            };
            if (const auto *St = dyn_cast<llvm::StoreInst>(&I))
            {
                effect("store", St->getPointerOperand(), St->getValueOperand(), "", false, !St->isVolatile());
                continue;
            }
            if (const auto *L = dyn_cast<llvm::LoadInst>(&I))
            {
                if (L->isVolatile())
                {
                    effect("load", L->getPointerOperand(), nullptr, "");
                }
                continue;
            }
            if (const auto *Copy = dyn_cast<llvm::MemIntrinsic>(&I))
            {
                effect("opaque", Copy->getRawDest(), nullptr, "block of memory written", false, !Copy->isVolatile());
                continue;
            }
            const auto *C = dyn_cast<llvm::CallBase>(&I);
            const auto *N = dyn_cast<llvm::IntrinsicInst>(&I);
            if (!C || N)
            {
                const bool harmless = I.isTerminator() || !I.mayHaveSideEffects() || (N && (N->isAssumeLikeIntrinsic() || N->doesNotReturn()));
                if (!harmless)
                {
                    effect("opaque", nullptr, nullptr, N ? N->getCalledFunction()->getName().str() : I.getOpcodeName());
                }
                continue;
            }
            if (const auto *A = dyn_cast<llvm::InlineAsm>(C->getCalledOperand()))
            {
                readAsm(
                    *C, *A, [&](const char *k, const llvm::Value *addr, const llvm::Value *value, const std::string &text) { effect(k, addr, value, text); });
                continue;
            }
            const llvm::Function *Callee = C->getCalledFunction();
            if (Callee && Callee->getName() == MARKER)
            {
                effect("call", nullptr, nullptr, "", true);
            }
            else if (Callee && Callee->getName() == "__builtin_rvtt_ttinsn")
            {
                effect("issue", nullptr, C->getArgOperand(1), "");
            }
            else if (Callee && Callee->getName() == "__builtin_rvtt_ttreplay")
            {
                effect("replay", nullptr, nullptr, "");
                llvm::json::Array args;
                for (unsigned i : {1, 2, 5, 6}) // start, length, execute while loading, load
                {
                    args.push_back(Reader(I, FAM).json(C->getArgOperand(i)));
                }
                (*out.back().getAsObject())["args"] = std::move(args);
            }
            else if (const Decl *D = Callee ? CG.GetDeclForMangledName(Callee->getName()) : nullptr;
                     !(C->doesNotReturn() && D && S.SM->isInSystemHeader(D->getLocation()))) // a failed library assertion
            {
                effect(
                    "opaque",
                    nullptr,
                    nullptr,
                    "call of " + (Callee ? llvm::demangle(Callee->getName().str()) : "a run-time function"),
                    decidedByHal(Callee, CG));
            }
        }
        return out;
    }

    // Does the code of `P` name anything of the HAL?
    static bool mentionsHal(const Stmt *St)
    {
        const auto *R = dyn_cast_or_null<DeclRefExpr>(St);
        const auto *C = dyn_cast_or_null<CallExpr>(St);
        return St &&
               ((R && isHalName(R->getDecl()->getQualifiedNameAsString())) || (C && isHalName(calledName(C))) || llvm::any_of(St->children(), mentionsHal));
    }

public:
    HalEffects(State &s, Sema &sema) : S(s), Sem(sema), Ctx(sema.getASTContext())
    {
    }

    // One fact for each of `roots` that could be run.
    void run(const std::vector<FunctionDecl *> &roots)
    {
        // An instance that the compiler rejects is an answer, not an error to print.
        DiagnosticsEngine &Diags = Ctx.getDiagnostics();
        const bool owned         = Diags.ownsClient();
        DiagnosticConsumer *old  = owned ? Diags.takeClient().release() : Diags.getClient();
        if (!std::getenv("LLK_AUDIT_DEBUG"))
        {
            Diags.setClient(new DiagnosticConsumer, true);
        }
        const auto restore = llvm::make_scope_exit([&] { Diags.setClient(old, owned); });
        std::vector<std::pair<FunctionDecl *, std::vector<Instance>>> runs;
        for (FunctionDecl *P : roots)
        {
            std::vector<Instance> good;
            const auto add = [&](std::vector<Instance> all)
            {
                for (Instance &I : all)
                {
                    if (check(I.fn) == Code::Good)
                    {
                        I.fn->addAttr(UsedAttr::CreateImplicit(Ctx));
                        good.push_back(std::move(I));
                    }
                }
            };
            for (bool sample : {false, true})
            {
                if (!good.empty() || isBroken(P) || isGeneric(P))
                {
                    break;
                }
                add(instances(P, sample));
            }
            std::set<std::int64_t> near;
            std::set<const FunctionDecl *> seen;
            for (const Instance &I : good)
            {
                if (!I.open.empty())
                {
                    hints(I.fn, seen, near);
                }
            }
            if (!near.empty())
            {
                add(instances(P, false, near));
            }
            runs.emplace_back(P, std::move(good));
        }

        llvm::LLVMContext LLVM;
        DiagnosticsEngine Quiet(new DiagnosticIDs, new DiagnosticOptions, new DiagnosticConsumer);
        HeaderSearchOptions HSO;
        PreprocessorOptions PPO;
        CodeGenOptions CGO;
        CGO.setDebugInfo(llvm::codegenoptions::DebugLineTablesOnly);
        CGO.DebugColumnInfo   = true;
        CGO.DiscardValueNames = false;
        CGO.OptimizationLevel = 2;
        std::unique_ptr<CodeGenerator> CG(CreateLLVMCodeGen(Quiet, "hal", &S.SM->getFileManager().getVirtualFileSystem(), HSO, PPO, CGO, LLVM));
        CG->Initialize(Ctx);
        for (const VarDecl *V : globals)
        {
            CG->HandleTopLevelDecl(DeclGroupRef(const_cast<VarDecl *>(V)));
        }
        for (const auto &[F, code] : verdict)
        {
            const FunctionDecl *Def = nullptr;
            if (code == Code::Good && F->isDefined(Def) && !F->isDependentContext())
            {
                CG->HandleTopLevelDecl(DeclGroupRef(const_cast<FunctionDecl *>(Def)));
            }
        }
        CG->HandleTranslationUnit(Ctx);
        llvm::Module *M = CG->GetModule();
        if (!M)
        {
            return;
        }
        llvm::PassBuilder PB;
        llvm::LoopAnalysisManager LAM;
        llvm::FunctionAnalysisManager FAM;
        llvm::CGSCCAnalysisManager CGAM;
        llvm::ModuleAnalysisManager MAM;
        PB.registerModuleAnalyses(MAM);
        PB.registerCGSCCAnalyses(CGAM);
        PB.registerFunctionAnalyses(FAM);
        PB.registerLoopAnalyses(LAM);
        PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
        markCalls(*M, *CG);
        optimize(*M, PB, MAM);
        if (std::getenv("LLK_AUDIT_DEBUG"))
        {
            M->print(llvm::errs(), nullptr);
        }
        for (const auto &[P, all] : runs)
        {
            std::set<std::string> seen;
            llvm::json::Array instances;
            for (const Instance &I : all)
            {
                const auto *Ctor        = dyn_cast<CXXConstructorDecl>(I.fn);
                const auto *Dtor        = dyn_cast<CXXDestructorDecl>(I.fn);
                const GlobalDecl Symbol = Ctor ? GlobalDecl(Ctor, Ctor_Base) : Dtor ? GlobalDecl(Dtor, Dtor_Base) : GlobalDecl(I.fn);
                const llvm::Function *F = M->getFunction(CG->GetMangledName(Symbol));
                if (F && alwaysFails(*F))
                {
                    continue;
                }
                if (!I.probe)
                {
                    reach(I.fn);
                }
                llvm::json::Object lost {{"k", "opaque"}, {"at", llvm::json::Array()}, {"text", "clang made no code for this function"}};
                llvm::json::Object o {{"effects", F ? effects(*F, FAM, *CG) : llvm::json::Array {std::move(lost)}}};
                if (!I.open.empty())
                {
                    o["open"] = I.open;
                }
                if (I.probe)
                {
                    o["probe"] = true;
                }
                llvm::json::Value v(std::move(o));
                if (seen.insert(llvm::formatv("{0}", v).str()).second)
                {
                    instances.push_back(std::move(v));
                }
            }
            const bool hal = llvm::any_of(
                instances,
                [](const llvm::json::Value &v)
                {
                    return llvm::any_of(
                        *v.getAsObject()->getArray("effects"), [](const llvm::json::Value &e) { return ranThroughHal(*e.getAsObject()->getArray("at")); });
                });
            if (!hal && !mentionsHal(P->getBody()))
            {
                continue;
            }
            Fact f;
            inScope(S, S.SM->getExpansionLoc(P->getBeginLoc()), f.file, f.line, f.off);
            f.family              = "hal_effects";
            f.name                = P->getNameAsString();
            f.endOff              = S.SM->getFileOffset(S.SM->getExpansionLoc(P->getEndLoc()));
            f.detail["instances"] = std::move(instances);
            f.detail["generic"]   = isGeneric(P);
            S.facts.push_back(std::move(f));
        }
        for (const auto &[file, off, line] : reached)
        {
            Fact f;
            f.family = "hal_reached";
            f.file   = file;
            f.off    = off;
            f.line   = line;
            S.facts.push_back(std::move(f));
        }
    }

    // A failed assertion on every path: these arguments are not valid ones. A call that does not
    // return is not one.
    static bool alwaysFails(const llvm::Function &F)
    {
        return llvm::none_of(F, [](const llvm::BasicBlock &B) { return isa<llvm::ReturnInst>(B.getTerminator()); }) &&
               llvm::any_of(
                   F,
                   [](const llvm::BasicBlock &B)
                   {
                       const auto *C = dyn_cast_or_null<llvm::CallBase>(B.getTerminator()->getPrevNode());
                       return isa<llvm::UnreachableInst>(B.getTerminator()) && !(C && C->doesNotReturn() && !isa<llvm::IntrinsicInst>(C));
                   });
    }

    // Inline everything and fold what is constant. No pass that moves or merges two effects:
    // each must keep the call site it came from.
    static void optimize(llvm::Module &M, llvm::PassBuilder &PB, llvm::ModuleAnalysisManager &MAM)
    {
        for (llvm::Function &F : M)
        {
            F.removeFnAttr(llvm::Attribute::NoInline);
            F.removeFnAttr(llvm::Attribute::OptimizeNone);
            if (F.isDeclaration())
            {
                continue;
            }
            F.addFnAttr(llvm::Attribute::AlwaysInline);
            // A failed LLK_ASSERT ends the path, so what it checks holds after it.
            for (llvm::BasicBlock &B : F)
            {
                const auto stop = llvm::find_if(
                    B,
                    [](const llvm::Instruction &I)
                    {
                        const auto *C = dyn_cast<llvm::CallBase>(&I);
                        const auto *A = C ? dyn_cast<llvm::InlineAsm>(C->getCalledOperand()) : nullptr;
                        return A && A->getAsmString() == "ebreak";
                    });
                if (stop != B.end())
                {
                    llvm::changeToUnreachable(&*stop);
                }
            }
        }
        const auto run = [&](const std::string &passes)
        {
            llvm::ModulePassManager MPM;
            llvm::cantFail(PB.parsePassPipeline(MPM, passes));
            MPM.run(M, MAM);
        };
        unsigned id      = 0;
        const char *Fold = "sroa,early-cse,sccp,instsimplify,simplifycfg";
        // Twice: folding can show which function a pointer calls.
        for (int round = 0; round < 2; ++round)
        {
            run("always-inline");
            // Two calls that differ in nothing would be merged into one without a place of its own.
            for (llvm::Function &F : M)
            {
                for (llvm::Instruction &I : llvm::instructions(F))
                {
                    if (auto *C = dyn_cast<llvm::CallBase>(&I); C && !isa<llvm::IntrinsicInst>(C))
                    {
                        C->addFnAttr(llvm::Attribute::get(M.getContext(), "llk-audit-call", std::to_string(id++)));
                    }
                }
            }
            run(llvm::formatv("function({0},loop-mssa(loop-rotate),loop(indvars,loop-unroll-full),{0})", Fold));
        }
    }
};

} // namespace
