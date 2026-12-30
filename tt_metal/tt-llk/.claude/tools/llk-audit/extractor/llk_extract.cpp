// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// llk_extract — the C++ front end of the LLK race-audit recall tool.
//
// It does ONE job: parse an LLK header with a real Clang AST + preprocessor and
// emit a *generic, semantics-free* JSON "fact base" of everything a race-audit
// checker might need. All hazard-specific meaning (which function produces a
// cfg pointer, which macro is a "consumer", which call is a semaphore wait)
// lives in the Python `registry.py`, NOT here. That separation is deliberate:
//
//   * The fragile, fidelity-critical work (parsing template/macro-heavy headers,
//     tracing pointer provenance through the AST, recovering macro names+args
//     the AST discards) needs libTooling and only needs to be gotten right once.
//   * The frequently-edited work (what names/signatures count as what) is data,
//     kept in the Python registry so that when an LLK signature changes you edit
//     one table, never this file.
//
// Facts emitted (filtered to the configured --path-filter [default tt_llk_]; paths
// containing "/tests/" are ALWAYS additionally excluded — test sources are not facts):
//   functions       every function definition + its source range
//   pointer_writes  assignments through a subscript/deref lvalue, with the
//                   PROVENANCE of the base pointer (the name of the function or
//                   variable, or "Class::member" of a pointer-to-volatile data
//                   member, that produced it) — the registry maps that name to
//                   a write kind (cfg32/cfg16/regfile_gpr/...)
//   pointer_reads   a volatile-pointer READ inside a loop (the hand-rolled busy-
//                   poll of a remotely-written L1 flag) — consumed by the
//                   noc-l1-invalidate check to flag a missing cache invalidate
//   calls           every call: callee name, callee source text (so template
//                   args like cfg_reg_rmw_tensix<FIELD> survive), first arg text,
//                   arg count, and for a member call the receiver expr + its type
//                   (recv/recv_type — the object/method CB/NoC/Semaphore API).
//                   A call into a --detail-ns namespace (the Blackhole HAL) also
//                   carries qual/targs/args/recv_node/value/end_off: its qualified
//                   name and its operands as expression nodes (see Describer),
//                   because there the operands ARE the instruction
//   unparsed        an expression clang could not resolve (text only): a hole
//   macros          macro expansions: every FUNCTION-LIKE macro, PLUS the
//                   object-like instruction macros (TTI_NOP/TTI_SFPNOP/...) and
//                   *_RMW field aliases (see MacroPass) — name + full text (args
//                   included). This is how the TTI_*/SEM*/... primitives, which
//                   the AST erases, are recovered
//   opcode_values   TT_OP_* expansions written in LLK source: an opcode VALUE
//                   bound for a MOP slot or a replay buffer, NOT an instruction
//                   issued at that line. A SEPARATE family so the instruction-
//                   consuming checks can never read one as an issued instruction;
//                   only mop-replay reads it (see MacroPass)
//
// Each fact carries its enclosing function name and a file:line:offset. The
// offset lets the Python side reason about ordering ("does a guard follow the
// write within this function?") deterministically.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "clang/AST/APValue.h"
#include "clang/AST/ASTConsumer.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendActions.h"
#include "clang/Lex/MacroArgs.h"
#include "clang/Lex/PPCallbacks.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Tooling/CommonOptionsParser.h"
#include "clang/Tooling/Tooling.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

using namespace clang;
using namespace clang::tooling;

static llvm::cl::OptionCategory ToolCat("llk-extract options");
// Single source for the default (used in both the help text and cl::init below).
#define DEFAULT_PATH_FILTER "tt_llk_"
static llvm::cl::opt<std::string> PathFilter(
    "path-filter",
    llvm::cl::desc("Only emit facts whose file path contains this substring "
                   "(default: " DEFAULT_PATH_FILTER ")"),
    llvm::cl::init(DEFAULT_PATH_FILTER),
    llvm::cl::cat(ToolCat));
#define DEFAULT_DETAIL_NS "hal"
static llvm::cl::opt<std::string> DetailNs(
    "detail-ns",
    llvm::cl::desc("Emit qualified name + operand nodes for calls into a top-level namespace "
                   "with this prefix (default: " DEFAULT_DETAIL_NS ")"),
    llvm::cl::init(DEFAULT_DETAIL_NS),
    llvm::cl::cat(ToolCat));
#define DEFAULT_INLINE_NS "hal_lib"
static llvm::cl::opt<std::string> InlineNs(
    "inline-ns",
    llvm::cl::desc("Describe the definition of a one-expression helper called in a top-level "
                   "namespace with this prefix (default: " DEFAULT_INLINE_NS ")"),
    llvm::cl::init(DEFAULT_INLINE_NS),
    llvm::cl::cat(ToolCat));
static llvm::cl::opt<std::string> ArchTag("arch", llvm::cl::desc("Architecture tag echoed into the JSON"), llvm::cl::init(""), llvm::cl::cat(ToolCat));

namespace
{

// A raw fact. `family` distinguishes the fact families; the remaining fields
// are populated as relevant per family (empty otherwise). Keeping one struct
// keeps ordering/attribution uniform.
struct Fact
{
    std::string family; // "function" | "pointer_write" | "call" | "macro" | "pointer_read" | "opcode_value" | "unparsed"
    std::string file;
    unsigned line   = 0;
    unsigned off    = 0;        // file offset of the (spelling) location
    unsigned endOff = 0;        // functions only: end of body
    std::string function;       // enclosing function (resolved in a post-pass)
    std::string name;           // function name / callee ident / macro name
    std::string text;           // macro full text / callee source text
    std::string op;             // pointer_write: assignment operator ("=", "|=", ...)
    std::string provenanceKind; // pointer_write: "call" | "var" | "member" | "cast" | "unresolved"
    std::string producer;       // pointer_write: init-callee name / var name / cast text
    std::string indexText;      // pointer_write: subscript index expression
    std::string arg0;           // call: first argument source text
    int argc = -1;              // call: explicit argument count (disambiguates overloads)
    std::string recv;           // call: member-call receiver expr text (e.g. "cb_buf")
    std::string recvType;       // call: member-call receiver TYPE name (e.g. "CircularBuffer")
    llvm::json::Object detail;  // call into --detail-ns: qual/targs/args/recv_node/value/end_off
};

struct State
{
    SourceManager *SM     = nullptr;
    const LangOptions *LO = nullptr;
    std::vector<Fact> facts;

    // Function ranges collected first, used to attribute every other fact to its
    // enclosing function.
    struct FnRange
    {
        std::string name, file;
        unsigned b, e;
    };

    std::vector<FnRange> fns;
    unsigned parseErrors = 0;
};

bool inScope(const State &S, SourceLocation L, std::string &file, unsigned &line, unsigned &off)
{
    SourceLocation Sp = S.SM->getSpellingLoc(L);
    if (Sp.isInvalid())
    {
        return false;
    }
    llvm::StringRef f = S.SM->getFilename(Sp);
    // Scope: keep only paths matching --path-filter, and NEVER a /tests/ path — test
    // sources (fixtures/harnesses) are not part of the audited surface (the skills'
    // enumeration greps apply the same `grep -v /tests/` exclusion).
    if (!f.contains(PathFilter) || f.contains("/tests/"))
    {
        return false;
    }
    file = f.str();
    line = S.SM->getSpellingLineNumber(Sp);
    off  = S.SM->getFileOffset(Sp);
    return true;
}

std::string srcText(const State &S, SourceRange R)
{
    return Lexer::getSourceText(CharSourceRange::getTokenRange(R), *S.SM, *S.LO).str();
}

// ---- Preprocessor pass: recover macro invocations the AST loses -------------
// TTI_*/TT_*/SEM*/... macros' names+args are gone by the time the AST exists. We
// record every FUNCTION-LIKE macro expansion AND the object-like INSTRUCTION macros
// (TTI_NOP/TTI_SFPNOP/... — argless but real instructions; see `instrLike` below).
// Other object-like macros are bare constants (register-address names) that already
// show up as pointer_write index text, so they are skipped as noise — EXCEPT the
// `*_RMW` composite aliases used by `cfg_rmw(FIELD_RMW, ...)`: `FIELD_RMW`
// expands to `FIELD_ADDR32, FIELD_SHAMT, FIELD_MASK` BEFORE the AST, so the field
// name is otherwise lost (the AST sees only the expanded numeric args). Capturing
// the `*_RMW` expansion by name lets the Python side resolve the target word.
class MacroPass : public PPCallbacks
{
    State &S;

public:
    explicit MacroPass(State &s) : S(s)
    {
    }

    void MacroExpands(const Token &NameTok, const MacroDefinition &MD, SourceRange Range, const MacroArgs *) override
    {
        const MacroInfo *MI = MD.getMacroInfo();
        if (!MI)
        {
            return;
        }
        const IdentifierInfo *II = NameTok.getIdentifierInfo();
        if (!II)
        {
            return;
        }
        llvm::StringRef nm = II->getName();
        // TT_INSN, TTI_INSN, TT_IP_* are pure encoding plumbing expanded inside the real
        // instruction macros — never a fact of its own.
        if (nm == "TT_INSN" || nm == "TTI_INSN" || nm.starts_with("TT_IP_"))
        {
            return;
        }
        // TT_OP_* is an opcode VALUE, not an issued instruction: it is destined for
        // a MOP slot or a replay buffer and executes where the expander issues it.
        // Two rules follow. (1) Drop the NESTED expansions — a TT_OP_*/TT_OP token
        // coming from inside another macro's replacement list spells at its #define
        // site in ckernel_ops.h, not at a use site (this is what the bare `TT_OP`
        // encoding helper always is). (2) Emit the source-written ones under their
        // OWN family, so no instruction-consuming checker can read an opcode value
        // as an instruction issued at that line — the exact recall error the
        // mop-replay check exists to prevent. Keep the prefix in step with
        // registry.is_mop_word(), which selects the same words on the Python side.
        const bool opcodeValue = nm.starts_with("TT_OP");
        if (opcodeValue && (NameTok.getLocation().isMacroID() || nm == "TT_OP"))
        {
            return;
        }
        // Capture function-like macros AND object-like INSTRUCTION macros
        // (TTI_NOP, TTI_TRNSPSRCA/B, TTI_SFPNOP, … carry no args but ARE real
        // Tensix instructions the AST erases), plus the *_RMW composite aliases.
        const bool instrLike = nm.starts_with("TTI_") || nm.starts_with("TT_");
        const bool wanted    = MI->isFunctionLike() || instrLike || nm.ends_with("_RMW");
        if (!wanted)
        {
            return;
        }
        Fact f;
        if (!inScope(S, Range.getBegin(), f.file, f.line, f.off))
        {
            return;
        }
        f.family = opcodeValue ? "opcode_value" : "macro";
        f.name   = II->getName().str();
        f.text   = srcText(S, Range);
        S.facts.push_back(std::move(f));
    }
};

// Best-effort receiver TYPE from a CONSTRUCTOR-style receiver text, e.g.
// "Semaphore<>(id)" / "Semaphore(id)" -> "Semaphore". Returns "" for a bare variable
// ("cb_index") or anything not starting with a Capitalized identifier immediately
// followed by '<' or '(' — deliberately tight so a dependent member call can only
// pick up a receiver type when the receiver is literally a type construction (never
// mislabels a variable), and the checkers' type gates (Semaphore/CircularBuffer/Noc)
// stay the arbiter.
static std::string recvTypeFromText(const std::string &t)
{
    size_t i = 0;
    while (i < t.size() && (t[i] == ' ' || t[i] == '\t'))
    {
        ++i;
    }
    if (i >= t.size() || t[i] < 'A' || t[i] > 'Z')
    {
        return "";
    }
    size_t j = i;
    while (j < t.size() && ((t[j] >= 'A' && t[j] <= 'Z') || (t[j] >= 'a' && t[j] <= 'z') || (t[j] >= '0' && t[j] <= '9') || t[j] == '_'))
    {
        ++j;
    }
    if (j < t.size() && (t[j] == '<' || t[j] == '('))
    {
        return t.substr(i, j - i);
    }
    return "";
}

// ---- Operand nodes (calls into --detail-ns only) -----------------------------
// A wrapper library that passes instruction operands as template arguments and
// aggregate descriptors hides them from a name/text match, so for such calls the
// operands are described structurally. A node is a JSON object with:
//   text    source text (shortened)
//   type    the canonical type, when it is known
//   val     the constant value, when clang can evaluate the expression: a number, or
//           {member: value} for a class (static constexpr members for an empty class)
//   ctor    {name, targs}: written template arguments of a `T<...>(...)` expression
//   fields  {member: node} of a braced initializer that is not a constant as a whole
//   alts    [node, node] of a conditional whose condition is not a constant
//   call    {qual, targs, args, recv_node, def} of a nested call that is not a constant
//   param   the name of the function or template parameter the expression is
//   bind    {tparams, targs} of the variable template the node was expanded from
// `def` describes a called --inline-ns helper, so that its caller's operands can be put
// in place of its parameters: {tparams, params} ([{name, default}]) and either
// `returns` (a node for each return statement) or `body` (the one call a void helper
// makes, unconditionally).
// No meaning is attached here: an expression that depends on a template parameter
// simply has no `val`, and the Python side must treat it as unknown.
class Describer
{
    State &S;
    ASTContext &Ctx;
    static constexpr int MAX_DEPTH = 7;

    static std::string shorten(std::string t, size_t limit = 200)
    {
        if (t.size() > limit)
        {
            t.resize(limit);
            t += "...";
        }
        return t;
    }

    static void baseFields(const APValue &V, const CXXRecordDecl *RD, llvm::json::Object &o, Describer &D, int depth)
    {
        unsigned b = 0;
        for (const CXXBaseSpecifier &BS : RD->bases())
        {
            const CXXRecordDecl *BD = BS.getType()->getAsCXXRecordDecl();
            if (BD && b < V.getStructNumBases() && V.getStructBase(b).isStruct())
            {
                baseFields(V.getStructBase(b), BD, o, D, depth);
            }
            ++b;
        }
        for (const FieldDecl *F : RD->fields())
        {
            if (F->getFieldIndex() < V.getStructNumFields() && !F->getName().empty())
            {
                o[F->getName()] = D.value(V.getStructField(F->getFieldIndex()), F->getType(), depth - 1);
            }
        }
    }

    // Value of the object an lvalue designates (a constexpr variable, no subobject path).
    llvm::json::Value pointee(const APValue &V, int depth)
    {
        if (!V.isLValue() || !V.hasLValuePath() || !V.getLValuePath().empty())
        {
            return nullptr;
        }
        const auto *VD = dyn_cast_or_null<VarDecl>(V.getLValueBase().dyn_cast<const ValueDecl *>());
        return VD ? variable(VD, depth) : llvm::json::Value(nullptr);
    }

    llvm::json::Value variable(const VarDecl *VD, int depth)
    {
        const Expr *Init = VD->getAnyInitializer();
        if (!VD->isConstexpr() || !Init || Init->isValueDependent() || VD->getType()->isDependentType())
        {
            return nullptr;
        }
        const APValue *V = VD->evaluateValue();
        return V ? value(*V, VD->getType(), depth) : llvm::json::Value(nullptr);
    }

public:
    Describer(State &s, ASTContext &c) : S(s), Ctx(c)
    {
    }

    llvm::json::Value value(const APValue &V, QualType T, int depth)
    {
        if (depth < 0)
        {
            return nullptr;
        }
        if (V.isInt())
        {
            return V.getInt().getExtValue();
        }
        if (V.isLValue())
        {
            return pointee(V, depth);
        }
        const CXXRecordDecl *RD = T.getNonReferenceType()->getAsCXXRecordDecl();
        if (V.isStruct() && RD)
        {
            llvm::json::Object o;
            baseFields(V, RD, o, *this, depth);
            if (o.empty())
            {
                for (const Decl *D : RD->decls())
                {
                    if (const auto *VD = dyn_cast<VarDecl>(D))
                    {
                        auto v = variable(VD, depth - 1);
                        if (v.kind() != llvm::json::Value::Null)
                        {
                            o[VD->getName()] = std::move(v);
                        }
                    }
                }
            }
            return o;
        }
        return nullptr;
    }

    llvm::json::Array templateArgs(llvm::ArrayRef<TemplateArgumentLoc> Args, int depth)
    {
        llvm::json::Array out;
        for (const TemplateArgumentLoc &A : Args)
        {
            if (A.getArgument().getKind() == TemplateArgument::Expression)
            {
                out.push_back(node(A.getSourceExpression(), depth - 1));
            }
            else
            {
                llvm::json::Object o;
                o["text"] = shorten(srcText(S, A.getSourceRange()));
                out.push_back(std::move(o));
            }
        }
        return out;
    }

    // The expression as written: without the implicit nodes clang wraps it in. An
    // explicit `T<...>(v)` is kept (IgnoreUnlessSpelledInSource drops it).
    static const Expr *spelled(const Expr *E)
    {
        while (E)
        {
            const Expr *N = E->IgnoreParenImpCasts();
            if (const auto *F = dyn_cast<FullExpr>(N))
            {
                N = F->getSubExpr();
            }
            else if (const auto *M = dyn_cast<MaterializeTemporaryExpr>(N))
            {
                N = M->getSubExpr();
            }
            else if (const auto *B = dyn_cast<CXXBindTemporaryExpr>(N))
            {
                N = B->getSubExpr();
            }
            else if (const auto *T = dyn_cast<SubstNonTypeTemplateParmExpr>(N))
            {
                N = T->getReplacement();
            }
            else if (const auto *P = dyn_cast<PackExpansionExpr>(N))
            {
                N = P->getPattern();
            }
            else if (const auto *C = dyn_cast<CXXConstructExpr>(N))
            {
                // An implicit copy or conversion.
                if (!isa<CXXTemporaryObjectExpr>(C) && C->getNumArgs() == 1 && !C->isListInitialization())
                {
                    N = C->getArg(0);
                }
            }
            if (N == E)
            {
                return E;
            }
            E = N;
        }
        return E;
    }

    // The variable template a dependent `name<...>` refers to, or null.
    static const VarDecl *variableTemplate(const Expr *E)
    {
        const auto *U = dyn_cast<UnresolvedLookupExpr>(E);
        if (!U || U->getNumDecls() != 1)
        {
            return nullptr;
        }
        const auto *VT = dyn_cast<VarTemplateDecl>((*U->decls_begin())->getUnderlyingDecl());
        return VT ? VT->getTemplatedDecl() : nullptr;
    }

    // The template arguments WRITTEN on a callee (empty when none are).
    llvm::ArrayRef<TemplateArgumentLoc> written(const Expr *Callee)
    {
        const Expr *E = Callee->IgnoreParenImpCasts();
        if (const auto *D = dyn_cast<DeclRefExpr>(E))
        {
            return D->template_arguments();
        }
        if (const auto *D = dyn_cast<MemberExpr>(E))
        {
            return D->template_arguments();
        }
        if (const auto *D = dyn_cast<OverloadExpr>(E))
        {
            return D->template_arguments();
        }
        if (const auto *D = dyn_cast<DependentScopeDeclRefExpr>(E))
        {
            return D->template_arguments();
        }
        if (const auto *D = dyn_cast<CXXDependentScopeMemberExpr>(E))
        {
            return {D->getTemplateArgs(), D->getNumTemplateArgs()};
        }
        return {};
    }

    llvm::json::Object parameter(const NamedDecl *P, const Expr *Default, int depth)
    {
        llvm::json::Object o;
        o["name"] = P->getName();
        if (Default)
        {
            o["default"] = node(Default, depth - 1);
        }
        return o;
    }

    llvm::json::Array templateParameters(const TemplateParameterList *L, int depth)
    {
        llvm::json::Array out;
        for (const NamedDecl *P : *L)
        {
            const auto *N = dyn_cast<NonTypeTemplateParmDecl>(P);
            out.push_back(parameter(P, N && N->hasDefaultArgument() ? N->getDefaultArgument() : nullptr, depth));
        }
        return out;
    }

    static void collectReturns(const Stmt *St, std::vector<const Expr *> &out)
    {
        if (!St || isa<LambdaExpr>(St))
        {
            return;
        }
        if (const auto *R = dyn_cast<ReturnStmt>(St))
        {
            if (R->getRetValue())
            {
                out.push_back(R->getRetValue());
            }
            return;
        }
        for (const Stmt *C : St->children())
        {
            collectReturns(C, out);
        }
    }

    // The definition of an --inline-ns helper (see `def` above), or an empty object.
    llvm::json::Object definition(const CallExpr *CE, const std::string &qual, int depth)
    {
        llvm::json::Object o;
        if (InlineNs.empty() || !llvm::StringRef(qual).starts_with(InlineNs) || depth < 1)
        {
            return o;
        }
        const FunctionDecl *FD = CE->getDirectCallee();
        if (!FD)
        {
            const auto *O = dyn_cast<OverloadExpr>(CE->getCallee()->IgnoreParenImpCasts());
            if (O && O->getNumDecls() == 1)
            {
                const auto *T = dyn_cast<FunctionTemplateDecl>((*O->decls_begin())->getUnderlyingDecl());
                FD            = T ? T->getTemplatedDecl() : nullptr;
            }
        }
        else if (const FunctionDecl *P = FD->getTemplateInstantiationPattern())
        {
            FD = P; // the operands as written, in terms of the parameters
        }
        const Stmt *Body = FD ? FD->getBody(FD) : nullptr;
        if (!Body)
        {
            return o;
        }
        if (const FunctionTemplateDecl *T = FD->getDescribedFunctionTemplate())
        {
            o["tparams"] = templateParameters(T->getTemplateParameters(), depth);
        }
        llvm::json::Array params;
        for (const ParmVarDecl *P : FD->parameters())
        {
            const bool dflt = P->hasDefaultArg() && !P->hasUninstantiatedDefaultArg() && !P->hasUnparsedDefaultArg();
            params.push_back(parameter(P, dflt ? P->getDefaultArg() : nullptr, depth));
        }
        o["params"] = std::move(params);
        if (!FD->getReturnType()->isVoidType())
        {
            std::vector<const Expr *> rets;
            collectReturns(Body, rets);
            llvm::json::Array returns;
            for (const Expr *R : rets)
            {
                returns.push_back(node(R, depth - 1));
            }
            o["returns"] = std::move(returns);
            return o;
        }
        const Expr *Only = nullptr;
        for (const Stmt *C : Body->children())
        {
            if (isa<DeclStmt>(C) || isa<NullStmt>(C))
            {
                continue;
            }
            if (Only || !isa<Expr>(C))
            {
                return {};
            }
            Only = cast<Expr>(C);
        }
        const auto *Call = Only ? dyn_cast<CallExpr>(spelled(Only)) : nullptr;
        if (!Call)
        {
            return {};
        }
        o["body"] = callParts(Call, depth - 1);
        return o;
    }

    // Qualified name of what a call refers to. An overload set (a dependent call) is
    // named by its first candidate: every candidate shares the qualified name.
    static std::string qualified(const CallExpr *CE)
    {
        if (const FunctionDecl *FD = CE->getDirectCallee())
        {
            return FD->getQualifiedNameAsString();
        }
        const Expr *E = CE->getCallee()->IgnoreParenImpCasts();
        if (const auto *O = dyn_cast<OverloadExpr>(E))
        {
            if (O->decls_begin() != O->decls_end())
            {
                return (*O->decls_begin())->getUnderlyingDecl()->getQualifiedNameAsString();
            }
        }
        if (const auto *D = dyn_cast<DeclRefExpr>(E))
        {
            return D->getDecl()->getQualifiedNameAsString();
        }
        if (const auto *D = dyn_cast<DependentScopeDeclRefExpr>(E))
        {
            return printed(D);
        }
        return "";
    }

    static std::string printed(const DependentScopeDeclRefExpr *D)
    {
        std::string q;
        llvm::raw_string_ostream os(q);
        D->getQualifier()->print(os, PrintingPolicy(LangOptions()));
        os << D->getDeclName();
        return os.str();
    }

    static const Expr *receiver(const CallExpr *CE)
    {
        if (const auto *M = dyn_cast<CXXMemberCallExpr>(CE))
        {
            return M->getImplicitObjectArgument();
        }
        const Expr *E = CE->getCallee()->IgnoreParenImpCasts();
        if (const auto *D = dyn_cast<CXXDependentScopeMemberExpr>(E))
        {
            return D->isImplicitAccess() ? nullptr : D->getBase();
        }
        if (const auto *U = dyn_cast<UnresolvedMemberExpr>(E))
        {
            return U->isImplicitAccess() ? nullptr : U->getBase();
        }
        return nullptr;
    }

    llvm::json::Object callParts(const CallExpr *CE, int depth)
    {
        llvm::json::Object o;
        const std::string qual = qualified(CE);
        if (llvm::json::Object def = definition(CE, qual, depth); !def.empty())
        {
            o["def"] = std::move(def);
        }
        o["qual"]  = qual;
        o["targs"] = templateArgs(written(CE->getCallee()), depth);
        llvm::json::Array args;
        for (const Expr *A : CE->arguments())
        {
            args.push_back(node(A, depth - 1));
        }
        o["args"] = std::move(args);
        if (const Expr *R = receiver(CE))
        {
            o["recv_node"] = node(R, depth - 1);
        }
        return o;
    }

    bool evaluate(const Expr *E, llvm::json::Value &out, int depth)
    {
        QualType T = E->getType();
        if (E->isValueDependent() || E->isTypeDependent() || E->containsErrors() || T.isNull() || T->isVoidType())
        {
            return false;
        }
        Expr::EvalResult R;
        if (E->isGLValue() && T->isRecordType() && E->EvaluateAsLValue(R, Ctx, true) && !R.HasSideEffects)
        {
            out = pointee(R.Val, depth);
            if (out.kind() != llvm::json::Value::Null)
            {
                return true;
            }
        }
        Expr::EvalResult V;
        if (!T->isRecordType() && !T->isIntegralOrEnumerationType())
        {
            return false;
        }
        if (!E->EvaluateAsRValue(V, Ctx, true) || V.HasSideEffects)
        {
            return false;
        }
        out = value(V.Val, T, depth);
        return out.kind() != llvm::json::Value::Null;
    }

    llvm::json::Object node(const Expr *E, int depth)
    {
        llvm::json::Object o;
        o["text"] = shorten(srcText(S, E->getSourceRange()));
        if (depth < 0)
        {
            return o;
        }
        if (const auto *D = dyn_cast<CXXDefaultInitExpr>(E))
        {
            return node(D->getExpr(), depth);
        }
        const Expr *X     = spelled(E);
        const VarDecl *VT = variableTemplate(X);
        QualType T        = VT ? VT->getType() : X->getType();
        if (!T.isNull() && !T->isDependentType() && (T->isRecordType() || T->isEnumeralType()))
        {
            o["type"] = T.getCanonicalType().getUnqualifiedType().getAsString(Ctx.getPrintingPolicy());
        }
        // The type written in a `T<...>(...)` / `T<...> {...}` expression.
        const TypeSourceInfo *TSI = nullptr;
        if (const auto *C = dyn_cast<ExplicitCastExpr>(X))
        {
            TSI = C->getTypeInfoAsWritten();
            X   = spelled(C->getSubExpr());
        }
        else if (const auto *C = dyn_cast<CXXTemporaryObjectExpr>(X))
        {
            TSI = C->getTypeSourceInfo();
        }
        else if (const auto *C = dyn_cast<CXXUnresolvedConstructExpr>(X))
        {
            TSI = C->getTypeSourceInfo();
            if (C->getNumArgs() == 1)
            {
                X = C->getArg(0)->IgnoreParenImpCasts();
            }
        }
        else if (const auto *C = dyn_cast<CXXScalarValueInitExpr>(X))
        {
            TSI = C->getTypeSourceInfo();
        }
        if (TSI)
        {
            llvm::json::Object c;
            c["name"]  = shorten(srcText(S, TSI->getTypeLoc().getSourceRange()));
            TypeLoc TL = TSI->getTypeLoc();
            if (auto EL = TL.getAs<ElaboratedTypeLoc>())
            {
                TL = EL.getNamedTypeLoc();
            }
            if (auto TST = TL.getAs<TemplateSpecializationTypeLoc>())
            {
                std::vector<TemplateArgumentLoc> as;
                for (unsigned i = 0; i < TST.getNumArgs(); ++i)
                {
                    as.push_back(TST.getArgLoc(i));
                }
                c["targs"] = templateArgs(as, depth);
                if (const TemplateDecl *TD = TST.getTypePtr()->getTemplateName().getAsTemplateDecl())
                {
                    c["qual"] = TD->getQualifiedNameAsString();
                }
            }
            o["ctor"] = std::move(c);
        }
        llvm::json::Value v = nullptr;
        if (evaluate(E, v, depth))
        {
            o["val"] = std::move(v);
            return o;
        }
        if (const auto *ILE = dyn_cast<InitListExpr>(X))
        {
            llvm::json::Object f;
            const InitListExpr *Sem = ILE->isSemanticForm() ? ILE : ILE->getSemanticForm();
            const CXXRecordDecl *RD = Sem && !Sem->getType().isNull() ? Sem->getType()->getAsCXXRecordDecl() : nullptr;
            if (RD)
            {
                unsigned i = RD->getNumBases();
                for (const FieldDecl *F : RD->fields())
                {
                    if (i < Sem->getNumInits())
                    {
                        f[F->getName()] = node(Sem->getInit(i), depth - 1);
                    }
                    ++i;
                }
            }
            else
            {
                for (const Expr *I : ILE->inits())
                {
                    const auto *D = dyn_cast<DesignatedInitExpr>(I);
                    if (D && D->size() == 1 && D->getDesignator(0)->isFieldDesignator())
                    {
                        f[D->getDesignator(0)->getFieldName()->getName()] = node(D->getInit(), depth - 1);
                    }
                }
            }
            o["fields"] = std::move(f);
        }
        else if (const auto *C = dyn_cast<ConditionalOperator>(X))
        {
            llvm::json::Value cond = nullptr;
            if (evaluate(C->getCond(), cond, depth) && cond.getAsInteger())
            {
                return node(*cond.getAsInteger() ? C->getTrueExpr() : C->getFalseExpr(), depth);
            }
            llvm::json::Array alts;
            alts.push_back(node(C->getTrueExpr(), depth - 1));
            alts.push_back(node(C->getFalseExpr(), depth - 1));
            o["alts"] = std::move(alts);
        }
        else if (const auto *CE = dyn_cast<CallExpr>(X))
        {
            o["call"] = callParts(CE, depth);
        }
        else
        {
            // A constexpr/const variable (or variable template) that is not a constant
            // here because it depends on a template parameter: describe what it is
            // initialized with. The initializer's own parameters stay unresolved.
            const auto *D  = dyn_cast<DeclRefExpr>(X);
            const auto *VD = D ? dyn_cast<VarDecl>(D->getDecl()) : VT;
            if (D && (isa<ParmVarDecl>(D->getDecl()) || isa<NonTypeTemplateParmDecl>(D->getDecl())))
            {
                o["param"] = D->getDecl()->getName();
                return o;
            }
            if (VD && VD->getType().isConstQualified() && VD->getInit())
            {
                llvm::json::Object init = node(VD->getInit(), depth - 1);
                init["text"]            = shorten(srcText(S, E->getSourceRange()));
                init["init"]            = shorten(srcText(S, VD->getInit()->getSourceRange()));
                if (VT && !init.get("bind"))
                {
                    llvm::json::Object bind;
                    bind["tparams"] = templateParameters(VT->getDescribedVarTemplate()->getTemplateParameters(), depth);
                    bind["targs"]   = templateArgs(cast<OverloadExpr>(X)->template_arguments(), depth);
                    init["bind"]    = std::move(bind);
                }
                for (const char *k : {"type", "ctor"})
                {
                    if (auto *V = o.get(k))
                    {
                        init[k] = *V;
                    }
                }
                return init;
            }
        }
        return o;
    }

    bool wants(const std::string &qual) const
    {
        return !DetailNs.empty() && llvm::StringRef(qual).starts_with(DetailNs);
    }

    // What produced the object a member call is made on, looking through the variable
    // it is held in: "hal::mop::loop" for `auto m = hal::mop::loop(..); m.patch(..)`.
    std::string origin(const Expr *E, int depth = 8)
    {
        E = depth > 0 ? spelled(E) : nullptr;
        if (const auto *D = dyn_cast_or_null<DeclRefExpr>(E))
        {
            const auto *VD = dyn_cast<VarDecl>(D->getDecl());
            return VD && VD->getInit() ? origin(VD->getInit(), depth - 1) : "";
        }
        if (const auto *CE = dyn_cast_or_null<CallExpr>(E))
        {
            std::string q = qualified(CE);
            return wants(q) ? q : origin(receiver(CE), depth - 1);
        }
        return "";
    }

    void describe(const CallExpr *CE, Fact &f)
    {
        std::string q    = qualified(CE);
        std::string from = q.empty() && !f.name.empty() ? origin(receiver(CE)) : "";
        if (!wants(q) && from.empty())
        {
            return;
        }
        f.detail = callParts(CE, MAX_DEPTH);
        if (!from.empty())
        {
            // The member's class is not known (its object has a dependent type).
            f.detail["qual"] = "?" + from + "::" + f.name;
        }
        SourceLocation B = S.SM->getSpellingLoc(CE->getBeginLoc());
        SourceLocation E = S.SM->getSpellingLoc(CE->getEndLoc());
        if (E.isValid() && S.SM->getFileID(E) == S.SM->getFileID(B))
        {
            f.detail["end_off"] = (std::int64_t)S.SM->getFileOffset(E);
        }
        llvm::json::Value v = nullptr;
        if (evaluate(CE, v, MAX_DEPTH))
        {
            f.detail["value"] = std::move(v);
        }
    }
};

// ---- AST pass: functions, pointer writes, pointer reads, calls --------------
class Visitor : public RecursiveASTVisitor<Visitor>
{
    State &S;
    Describer D;
    // Lexical loop nesting depth. A volatile-pointer READ is only emitted (as a
    // pointer_read fact) when inside a loop — the hand-rolled busy-poll pattern the
    // noc-l1-invalidate check looks for. Gating on loops also keeps the fact count
    // (and any tt-llk noise) far smaller than emitting every rvalue load.
    int loopDepth = 0;

    // Trace a base pointer expression to the thing that produced it, so the
    // registry can decide what register space it points at. We report the raw
    // producer name; we do NOT decide its meaning here.
    //   - initialized from a call    -> provenanceKind="call", producer=callee
    //   - a plain variable           -> provenanceKind="var",  producer=var name
    //   - a reinterpret/C-style cast -> provenanceKind="cast", producer=cast text
    // (When none of these classify, the caller stamps provenanceKind="unresolved"
    //  with the raw base text as producer — a visible, non-dropped write.)
    // Classify a call/cast producer expr. Returns true (setting kind+producer) if
    // E is a CallExpr or a reinterpret/C-style cast; false otherwise. Used on both
    // a base pointer expr and a variable's initializer (same rule, one place).
    bool classifyProducer(const Expr *E, std::string &kind, std::string &producer)
    {
        if (const auto *CE = dyn_cast<CallExpr>(E))
        {
            kind = "call";
            if (const FunctionDecl *FD = CE->getDirectCallee())
            {
                producer = FD->getNameAsString();
            }
            return true;
        }
        if (isa<CXXReinterpretCastExpr>(E) || isa<CStyleCastExpr>(E))
        {
            kind     = "cast";
            producer = srcText(S, E->getSourceRange());
            return true;
        }
        return false;
    }

    // (base, index text) of a subscript. getBase()/getIdx() tell the two apart by
    // the integer type of the index, so for a type-dependent index they come back
    // SWAPPED; `ptr[i]` is the only form in use, so take the left side then.
    std::pair<const Expr *, std::string> subscript(const ArraySubscriptExpr *ASE)
    {
        const bool dep  = ASE->getLHS()->isTypeDependent() || ASE->getRHS()->isTypeDependent();
        const Expr *Idx = dep ? ASE->getRHS() : ASE->getIdx();
        return {dep ? ASE->getLHS() : ASE->getBase(), srcText(S, Idx->getSourceRange())};
    }

    void provenance(const Expr *Base, std::string &kind, std::string &producer)
    {
        const Expr *E = Base->IgnoreParenImpCasts();
        if (classifyProducer(E, kind, producer))
        {
            return;
        }
        if (const auto *DRE = dyn_cast<DeclRefExpr>(E))
        {
            if (const auto *VD = dyn_cast<VarDecl>(DRE->getDecl()))
            {
                // Prefer the variable's initializer provenance (e.g. cfg = get_cfg_pointer()).
                if (const Expr *Init = VD->getInit())
                {
                    if (classifyProducer(Init->IgnoreParenImpCasts(), kind, producer))
                    {
                        return;
                    }
                }
                kind     = "var";
                producer = VD->getNameAsString();
            }
        }
        // A pointer data member of the enclosing object (`words_[i] = v`), named by its
        // class. Restricted to a pointer-to-volatile (MMIO) member: a member array is a
        // plain in-memory table.
        if (const auto *ME = dyn_cast<MemberExpr>(E))
        {
            const auto *F = dyn_cast<FieldDecl>(ME->getMemberDecl());
            if (F && isa<CXXThisExpr>(ME->getBase()->IgnoreParenImpCasts()) && F->getType()->isPointerType() &&
                F->getType()->getPointeeType().isVolatileQualified())
            {
                kind     = "member";
                producer = F->getParent()->getNameAsString() + "::" + F->getNameAsString();
            }
        }
    }

public:
    Visitor(State &s, ASTContext &Ctx) : S(s), D(s, Ctx)
    {
    }

    bool VisitFunctionDecl(FunctionDecl *FD)
    {
        if (!FD->doesThisDeclarationHaveABody())
        {
            return true;
        }
        std::string file;
        unsigned line, off;
        if (!inScope(S, FD->getBeginLoc(), file, line, off))
        {
            return true;
        }
        // The end offset must be in the SAME file as the begin offset, else the
        // [b,e] range compares offsets across two files and mis-attributes facts.
        // If the end's spelling is in a different file (macro-wrapped body), fall
        // back to `off` (the Python FactBase then extends it to the next function).
        SourceLocation B = S.SM->getSpellingLoc(FD->getBeginLoc());
        SourceLocation E = S.SM->getSpellingLoc(FD->getEndLoc());
        unsigned endOff  = (E.isValid() && S.SM->getFileID(E) == S.SM->getFileID(B)) ? S.SM->getFileOffset(E) : off;
        State::FnRange fr {FD->getNameAsString(), file, off, endOff};
        S.fns.push_back(fr);
        Fact f;
        f.family = "function";
        f.file   = file;
        f.line   = line;
        f.off    = off;
        f.endOff = fr.e;
        f.name   = fr.name;
        S.facts.push_back(std::move(f));
        return true;
    }

    bool VisitBinaryOperator(BinaryOperator *BO)
    {
        if (!BO->isAssignmentOp())
        {
            return true;
        }
        const Expr *lhs  = BO->getLHS()->IgnoreParenImpCasts();
        const Expr *base = nullptr;
        std::string indexText;
        if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(lhs))
        {
            std::tie(base, indexText) = subscript(ASE);
        }
        else if (const auto *UO = dyn_cast<UnaryOperator>(lhs))
        {
            if (UO->getOpcode() == UO_Deref)
            {
                base = UO->getSubExpr();
            }
        }
        if (!base)
        {
            return true;
        }
        Fact f;
        if (!inScope(S, BO->getOperatorLoc(), f.file, f.line, f.off))
        {
            return true;
        }
        f.family    = "pointer_write";
        f.op        = BinaryOperator::getOpcodeStr(BO->getOpcode()).str();
        f.indexText = indexText;
        provenance(base, f.provenanceKind, f.producer);
        if (f.producer.empty())
        {
            // Provenance didn't resolve to a named producer (template-dependent
            // accessor, macro-generated cast, non-VarDecl base). Emit the write
            // anyway, marked "unresolved", so it is VISIBLE rather than silently
            // dropped. Force the kind to "unresolved" so the registry never
            // MIS-classifies it from the fallback text (it will simply ignore it).
            f.provenanceKind = "unresolved";
            f.producer       = srcText(S, base->getSourceRange());
            if (f.producer.empty())
            {
                f.producer = "<unresolved>";
            }
        }
        S.facts.push_back(std::move(f));
        return true;
    }

    // An expression clang could not resolve (an undeclared name, no viable overload):
    // the call in it exists in no other fact. Kept as text so the hole is visible.
    bool VisitRecoveryExpr(RecoveryExpr *RE)
    {
        Fact f;
        if (inScope(S, RE->getBeginLoc(), f.file, f.line, f.off))
        {
            f.family = "unparsed";
            f.text   = srcText(S, RE->getSourceRange()).substr(0, 300);
            S.facts.push_back(std::move(f));
        }
        return true;
    }

    bool VisitCallExpr(CallExpr *CE)
    {
        const FunctionDecl *FD = CE->getDirectCallee();
        std::string callee     = FD && FD->getIdentifier() ? FD->getName().str() : "";
        // Fallback when there is no resolved direct callee: a TEMPLATE / OVERLOADED /
        // dependent call (getDirectCallee()==null) still has its written name in the
        // AST. Without this, the kernel API — which is almost entirely templates /
        // overloads (cb_push_back, cb_reserve_back, noc_async_read, noc_semaphore_inc,
        // tt_memmove<...>) — is dropped to an EMPTY name, and every name-keyed checker
        // silently misses it (a latent kernel-tier false-negative, esp. under any
        // partial parse). Recover the free-function identifier from the callee expr;
        // member-call methods keep flowing through the recv/recvType path below.
        if (callee.empty())
        {
            const Expr *ce = CE->getCallee()->IgnoreParenImpCasts();
            if (const auto *ULE = dyn_cast<UnresolvedLookupExpr>(ce))
            {
                callee = ULE->getName().getAsString();
            }
            else if (const auto *DRE = dyn_cast<DeclRefExpr>(ce))
            {
                callee = DRE->getNameInfo().getName().getAsString();
            }
            else if (const auto *DSDR = dyn_cast<DependentScopeDeclRefExpr>(ce))
            {
                callee = DSDR->getDeclName().getAsString();
            }
            // Dependent/unresolved MEMBER call (obj.method() where obj is template-
            // typed): the modern ttnn object API (cb.push_back(), Semaphore<>(id).up())
            // — without this the method name is dropped and cb-sync / noc-atomic-exit
            // miss it. The receiver is recovered below.
            else if (const auto *DSM = dyn_cast<CXXDependentScopeMemberExpr>(ce))
            {
                callee = DSM->getMember().getAsString();
            }
            else if (const auto *UME = dyn_cast<UnresolvedMemberExpr>(ce))
            {
                callee = UME->getMemberName().getAsString();
            }
        }
        // Keep the callee's written text too, so template args (e.g.
        // cfg_reg_rmw_tensix<FIELD>) survive for the registry to parse.
        Fact f;
        if (!inScope(S, CE->getBeginLoc(), f.file, f.line, f.off))
        {
            return true;
        }
        f.family = "call";
        f.name   = callee;
        f.text   = srcText(S, CE->getCallee()->getSourceRange());
        if (callee.empty() && f.text.empty())
        {
            return true;
        }
        f.argc = static_cast<int>(CE->getNumArgs());
        if (CE->getNumArgs() >= 1)
        {
            f.arg0 = srcText(S, CE->getArg(0)->getSourceRange());
        }
        // Object/method-style API (modern ttnn kernels): cb_buf.reserve_back(1),
        // noc.async_read(...). The callee name is the METHOD ("reserve_back"), so
        // also capture the RECEIVER expr text (for per-object grouping — the CB id
        // is the receiver, not arg0) and the receiver TYPE (to disambiguate a CB
        // method from an unrelated same-named method like std::vector::push_back).
        if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(CE))
        {
            if (const Expr *Obj = MCE->getImplicitObjectArgument())
            {
                f.recv = srcText(S, Obj->getSourceRange());
                // getObjectType() computes getImplicitObjectArgument()->getType(),
                // so it MUST stay inside this null guard: a null implicit object
                // (the "FIXME: member pointers" fallback) would otherwise crash the
                // extractor and drop every fact for the whole TU — a silent capture
                // hole (false-all-clear). getAsCXXRecordDecl() is likewise gated.
                QualType objTy = MCE->getObjectType();
                // Guard isNull() FIRST: objTy->getAsCXXRecordDecl() dereferences the
                // QualType (operator-> = getTypePtr()), which asserts/segfaults on a
                // null type. A null object type would otherwise crash the TU.
                if (objTy.isNull())
                {
                    // leave recvType empty
                }
                else if (const CXXRecordDecl *RD = objTy->getAsCXXRecordDecl())
                {
                    f.recvType = RD->getNameAsString();
                }
                else
                {
                    f.recvType = objTy.getUnqualifiedType().getAsString();
                }
            }
        }
        // Dependent/unresolved member call (not a CXXMemberCallExpr): recover the
        // receiver text so per-object grouping + the receiver-type heuristic work.
        if (f.recv.empty())
        {
            const Expr *ce2 = CE->getCallee()->IgnoreParenImpCasts();
            if (const auto *DSM = dyn_cast<CXXDependentScopeMemberExpr>(ce2))
            {
                if (!DSM->isImplicitAccess())
                {
                    f.recv = srcText(S, DSM->getBase()->getSourceRange());
                }
            }
            else if (const auto *UME = dyn_cast<UnresolvedMemberExpr>(ce2))
            {
                if (!UME->isImplicitAccess())
                {
                    f.recv = srcText(S, UME->getBase()->getSourceRange());
                }
            }
        }
        // When the receiver TYPE didn't resolve (dependent parse), recover it from a
        // constructor-style receiver text ("Semaphore<>(id)" -> "Semaphore"). Tightly
        // scoped (see recvTypeFromText) so a bare variable never gets a spurious type.
        if (f.recvType.empty() && !f.recv.empty())
        {
            f.recvType = recvTypeFromText(f.recv);
        }
        D.describe(CE, f);
        S.facts.push_back(std::move(f));
        return true;
    }

    // --- loop nesting: bump loopDepth around each loop body so a volatile-pointer
    // read can tell whether it is a busy-poll (inside a loop) vs a one-shot load.
    bool TraverseWhileStmt(WhileStmt *L)
    {
        ++loopDepth;
        bool r = RecursiveASTVisitor::TraverseWhileStmt(L);
        --loopDepth;
        return r;
    }

    bool TraverseForStmt(ForStmt *L)
    {
        ++loopDepth;
        bool r = RecursiveASTVisitor::TraverseForStmt(L);
        --loopDepth;
        return r;
    }

    bool TraverseDoStmt(DoStmt *L)
    {
        ++loopDepth;
        bool r = RecursiveASTVisitor::TraverseDoStmt(L);
        --loopDepth;
        return r;
    }

    bool TraverseCXXForRangeStmt(CXXForRangeStmt *L)
    {
        ++loopDepth;
        bool r = RecursiveASTVisitor::TraverseCXXForRangeStmt(L);
        --loopDepth;
        return r;
    }

    // A VOLATILE-pointer READ inside a loop: an rvalue load (LValueToRValue) through
    // a `*ptr` / `ptr[i]` whose accessed type is volatile-qualified — the shape of a
    // hand-rolled poll of a remotely-written L1 flag. Emitted as a pointer_read fact
    // (with the same provenance the writes carry, so the checker can see get_semaphore
    // etc.). NOT a write: the LHS of an assignment is not an LValueToRValue cast, so
    // this never double-counts a store.
    bool VisitImplicitCastExpr(ImplicitCastExpr *ICE)
    {
        if (ICE->getCastKind() != CK_LValueToRValue || loopDepth == 0)
        {
            return true;
        }
        const Expr *sub  = ICE->getSubExpr()->IgnoreParens();
        const Expr *base = nullptr;
        std::string indexText;
        if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(sub))
        {
            std::tie(base, indexText) = subscript(ASE);
        }
        else if (const auto *UO = dyn_cast<UnaryOperator>(sub))
        {
            if (UO->getOpcode() == UO_Deref)
            {
                base = UO->getSubExpr();
            }
        }
        if (!base || !sub->getType().isVolatileQualified())
        {
            return true; // not a volatile pointer deref/subscript read
        }
        Fact f;
        if (!inScope(S, ICE->getExprLoc(), f.file, f.line, f.off))
        {
            return true;
        }
        f.family    = "pointer_read";
        f.op        = "read";
        f.indexText = indexText;
        provenance(base, f.provenanceKind, f.producer);
        if (f.producer.empty())
        {
            f.provenanceKind = "unresolved";
            f.producer       = srcText(S, base->getSourceRange());
            if (f.producer.empty())
            {
                f.producer = "<unresolved>";
            }
        }
        S.facts.push_back(std::move(f));
        return true;
    }
};

// ---- Consumer: attribute facts to functions, emit JSON ----------------------
class Emit : public ASTConsumer
{
    State &S;

    const State::FnRange *enclosing(const std::string &file, unsigned off)
    {
        const State::FnRange *best = nullptr;
        for (const auto &fr : S.fns)
        {
            if (fr.file == file && fr.b <= off && off <= fr.e)
            {
                if (!best || fr.b > best->b)
                {
                    best = &fr;
                }
            }
        }
        return best;
    }

public:
    explicit Emit(State &s) : S(s)
    {
    }

    void HandleTranslationUnit(ASTContext &Ctx) override
    {
        S.parseErrors = Ctx.getDiagnostics().getClient()->getNumErrors();
        // Attribute non-function facts to their enclosing function.
        for (auto &f : S.facts)
        {
            if (f.family == "function")
            {
                continue;
            }
            if (const auto *fr = enclosing(f.file, f.off))
            {
                f.function = fr->name;
            }
        }
        llvm::json::Array arr;
        for (auto &f : S.facts)
        {
            llvm::json::Object o = std::move(f.detail);
            o["family"]          = f.family;
            o["file"]            = f.file;
            o["line"]            = (std::int64_t)f.line;
            o["off"]             = (std::int64_t)f.off;
            if (!f.function.empty())
            {
                o["function"] = f.function;
            }
            if (!f.name.empty())
            {
                o["name"] = f.name;
            }
            if (!f.text.empty())
            {
                o["text"] = f.text;
            }
            if (f.family == "function")
            {
                o["end_off"] = (std::int64_t)f.endOff;
            }
            if (f.family == "pointer_write" || f.family == "pointer_read")
            {
                o["op"]              = f.op;
                o["provenance_kind"] = f.provenanceKind;
                o["producer"]        = f.producer;
                o["index_text"]      = f.indexText;
            }
            const bool isCall = f.family == "call";
            if (isCall && !f.arg0.empty())
            {
                o["arg0"] = f.arg0;
            }
            if (isCall && f.argc >= 0)
            {
                o["argc"] = f.argc;
            }
            if (isCall && !f.recv.empty())
            {
                o["recv"] = f.recv;
            }
            if (isCall && !f.recvType.empty())
            {
                o["recv_type"] = f.recvType;
            }
            arr.push_back(std::move(o));
        }
        llvm::json::Object root;
        root["arch"]         = ArchTag.getValue();
        root["parse_errors"] = (std::int64_t)S.parseErrors;
        root["facts"]        = std::move(arr);
        llvm::outs() << llvm::formatv("{0}", llvm::json::Value(std::move(root))) << "\n";
    }
};

class Action : public ASTFrontendAction
{
    State St;

public:
    bool BeginSourceFileAction(CompilerInstance &CI) override
    {
        St    = State {};
        St.SM = &CI.getSourceManager();
        St.LO = &CI.getLangOpts();
        CI.getPreprocessor().addPPCallbacks(std::make_unique<MacroPass>(St));
        return true;
    }

    std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance &CI, llvm::StringRef) override
    {
        St.SM = &CI.getSourceManager();
        St.LO = &CI.getLangOpts();

        class Run : public ASTConsumer
        {
            State &S;

        public:
            explicit Run(State &s) : S(s)
            {
            }

            void HandleTranslationUnit(ASTContext &Ctx) override
            {
                Visitor(S, Ctx).TraverseDecl(Ctx.getTranslationUnitDecl());
                Emit(S).HandleTranslationUnit(Ctx);
            }
        };

        return std::make_unique<Run>(St);
    }
};

} // namespace

int main(int argc, const char **argv)
{
    auto Expected = CommonOptionsParser::create(argc, argv, ToolCat);
    if (!Expected)
    {
        llvm::errs() << llvm::toString(Expected.takeError());
        return 1;
    }
    ClangTool Tool(Expected->getCompilations(), Expected->getSourcePathList());
    return Tool.run(newFrontendActionFactory<Action>().get());
}
