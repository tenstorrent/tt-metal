#if defined(TYPE_FIRMWARE) + defined(TYPE_KERNEL) != 1
#error "Exactly one of TYPE_FIRMWARE and TYPE_KERNEL must be defined"
#endif

#if (defined(COMPILE_FOR_BRISC) + defined(COMPILE_FOR_NCRISC) +         \
     defined(COMPILE_FOR_IERISC) + defined(COMPILE_FOR_SUBORDINATE_IERISC) +  \
     defined(COMPILE_FOR_TRISC) + defined(COMPILE_FOR_MAIN_AERISC) + defined(COMPILE_FOR_SUBORDINATE_AERISC) + \
     defined(COMPILE_FOR_AERISC) + defined(COMPILE_FOR_DM) + defined(COMPILE_FOR_DRISC)) != 1
#error "Exactly one COMPILE_FOR_${PROC}RISC must be defined"
#endif

OUTPUT_FORMAT("elf32-littleriscv", "elf32-littleriscv",
	      "elf32-littleriscv")
OUTPUT_ARCH(riscv)

#include "dev_mem_map.h"

/* Fake VMAs for the kernel profiler's observability event metadata sections below. The value is arbitrary: both
   sections are (INFO), so they are non-ALLOC, never appear in a PT_LOAD and are never placed on the
   device, and the host resolves the pointers they hold by subtracting the section's own sh_addr
   (llrt/observability_event_meta.cpp). They only need a defined base so that the link-time pointers from
   .tt_event_descriptor_meta into .tt_event_descriptor_str are well-formed. Kept 1 MB apart and clear of the device memory
   map, continuing the ladder the .device_print_strings sections started at 0x6400000. */
#define TT_EVENT_DESCRIPTOR_STR_VMA 0x6600000
#define TT_EVENT_DESCRIPTOR_META_VMA 0x6700000

#if defined(COMPILE_FOR_BRISC)
#define DATA_START MEM_LOCAL_BASE
#define DATA_SIZE MEM_BRISC_LOCAL_SIZE
#define STACK_MIN_SIZE MEM_BRISC_STACK_MIN_SIZE
#define TEXT_START MEM_BRISC_FIRMWARE_BASE
#if defined(TYPE_FIRMWARE)
#define TEXT_SIZE MEM_BRISC_FIRMWARE_SIZE
#else
#define TEXT_SIZE MEM_BRISC_KERNEL_SIZE
#endif

#elif defined(COMPILE_FOR_NCRISC)
#define DATA_START MEM_LOCAL_BASE
#define DATA_SIZE MEM_NCRISC_LOCAL_SIZE
#define STACK_MIN_SIZE MEM_NCRISC_STACK_MIN_SIZE
#if defined(TYPE_FIRMWARE) || !defined(ARCH_WORMHOLE)
#define TEXT_START MEM_NCRISC_FIRMWARE_BASE
#else
#define TEXT_START MEM_NCRISC_KERNEL_BASE
#endif
#if defined(TYPE_FIRMWARE)
#define TEXT_SIZE MEM_NCRISC_FIRMWARE_SIZE
#else
#define TEXT_SIZE MEM_NCRISC_KERNEL_SIZE
#endif

#elif defined(COMPILE_FOR_IERISC)
#define DATA_START MEM_LOCAL_BASE
#define DATA_SIZE MEM_IERISC_LOCAL_SIZE
#define STACK_MIN_SIZE MEM_IERISC_STACK_MIN_SIZE
#define TEXT_START MEM_IERISC_FIRMWARE_BASE
#if defined(TYPE_FIRMWARE)
#define TEXT_SIZE MEM_IERISC_FIRMWARE_SIZE
#else
#define TEXT_SIZE MEM_IERISC_KERNEL_SIZE
#endif

#elif defined(COMPILE_FOR_SUBORDINATE_IERISC)
#define DATA_START MEM_LOCAL_BASE
#define DATA_SIZE MEM_SUBORDINATE_IERISC_LOCAL_SIZE
#define STACK_MIN_SIZE MEM_SUBORDINATE_IERISC_STACK_MIN_SIZE
#define TEXT_START MEM_SUBORDINATE_IERISC_FIRMWARE_BASE
#if defined(TYPE_FIRMWARE)
#define TEXT_SIZE MEM_SUBORDINATE_IERISC_FIRMWARE_SIZE
#else
#define TEXT_SIZE MEM_IERISC_KERNEL_SIZE
#endif

#elif defined(COMPILE_FOR_TRISC)
#define TRISC_SELECT__(BEFORE,MIDDLE,AFTER) BEFORE##TRISC##MIDDLE##AFTER
#define TRISC_SELECT_(BEFORE,MIDDLE,AFTER) TRISC_SELECT__(BEFORE,MIDDLE,AFTER)
#define TRISC_SELECT(BEFORE,AFTER) TRISC_SELECT_(BEFORE,COMPILE_FOR_TRISC,AFTER)

#define DATA_START MEM_LOCAL_BASE
#define DATA_SIZE MEM_TRISC_LOCAL_SIZE
#define STACK_MIN_SIZE TRISC_SELECT(MEM_,_STACK_MIN_SIZE)
#define TEXT_START TRISC_SELECT(MEM_,_FIRMWARE_BASE)
#if defined(TYPE_FIRMWARE)
#define TEXT_SIZE TRISC_SELECT(MEM_,_FIRMWARE_SIZE)
#else
#define TEXT_SIZE TRISC_SELECT(MEM_,_KERNEL_SIZE)
#endif

#elif defined(COMPILE_FOR_AERISC) || defined(COMPILE_FOR_MAIN_AERISC)
#define DATA_START MEM_AERISC_LOCAL_BASE
#define DATA_SIZE MEM_AERISC_LOCAL_SIZE
#define STACK_MIN_SIZE 0
#define TEXT_START MEM_AERISC_FIRMWARE_BASE
#if defined(TYPE_FIRMWARE)
#define TEXT_SIZE MEM_AERISC_FIRMWARE_SIZE
#else
#define TEXT_SIZE MEM_AERISC_KERNEL_SIZE
#endif

#elif defined(COMPILE_FOR_SUBORDINATE_AERISC)
#define DATA_START MEM_SUBORDINATE_AERISC_LOCAL_BASE
#define DATA_SIZE MEM_SUBORDINATE_AERISC_LOCAL_SIZE
#define STACK_MIN_SIZE MEM_SUBORDINATE_AERISC_STACK_MIN_SIZE
#define TEXT_START MEM_SUBORDINATE_AERISC_FIRMWARE_BASE
#if defined(TYPE_FIRMWARE)
#define TEXT_SIZE MEM_SUBORDINATE_AERISC_FIRMWARE_SIZE
#else
#define TEXT_SIZE MEM_AERISC_KERNEL_SIZE
#endif

#elif defined (COMPILE_FOR_DM)
#define DM_SELECT_(BEFORE,MIDDLE,AFTER) BEFORE##MIDDLE##AFTER
#define DM_SELECT(BEFORE,MIDDLE,AFTER) DM_SELECT_(BEFORE,MIDDLE,AFTER)
#define DATA_START DM_SELECT(MEM_DM,COMPILE_FOR_DM,_LOCAL_BASE)
#define DATA_SIZE MEM_DM_LOCAL_SIZE
#define STACK_MIN_SIZE MEM_BRISC_STACK_MIN_SIZE
#define TEXT_START MEM_DM_FIRMWARE_BASE
#if defined(TYPE_FIRMWARE)
#define TEXT_SIZE MEM_DM_FIRMWARE_SIZE
#else
#define TEXT_SIZE MEM_DM_KERNEL_SIZE
#endif

#elif defined(COMPILE_FOR_DRISC)
#define DATA_START MEM_LOCAL_BASE
#define DATA_SIZE MEM_DRISC_LOCAL_SIZE
#define STACK_MIN_SIZE MEM_DRISC_STACK_MIN_SIZE
#define TEXT_START MEM_DRISC_FIRMWARE_BASE
#define TEXT_SIZE MEM_DRISC_FIRMWARE_SIZE

#else
#error "compiling for unknown"
#endif

/* Compute kernels: the compiler can generate the start-up code that initialises a kernel's static
   objects (sfpi: a call to a function declared [[gnu::rvtt_init_data]], see firmware/src/tt-1xx/trisck.cc).
   Those objects are in sections named .sbss.tt_init_code* and .bss.tt_init_code*, with no load
   image; what is too large to initialise with a few stores is copied from an image in .tt_init_image*.
   They get output sections of their own (.tt_init_data, .tt_init_image), so that .data and .bss hold
   exactly the data that the compiler did not handle, which the kernel build then deals with
   (jit_build/kernel_init_leftover.cpp). A compiler without the feature produces none of these input
   sections, and the output sections stay empty.  */
#if defined(TYPE_KERNEL) && defined(COMPILE_FOR_TRISC)
#define KERNEL_INIT_CODE 1
#endif

ENTRY(_start)

PHDRS {
  attributes 0x70000003;
  text PT_LOAD;
  data PT_LOAD;
}

SECTIONS
{
  /* DEVICE_PRINT string table – file-only section, VMA = 0x6400000 */
  .device_print_strings 0x6400000 (INFO) :
  {
    __device_print_strings_start = .;
    KEEP(*(.device_print_strings))
    __device_print_strings_end = .;
    . = ALIGN(4);
  }

  /* DEVICE_PRINT strings info table – file-only section, VMA = 0x6500000 */
  .device_print_strings_info 0x6500000 (INFO) :
  {
      __device_print_strings_info_start = .;
      KEEP(*(.device_print_strings_info))
      __device_print_strings_info_end = .;
    . = ALIGN(4);
  }

  /* Observability event names + __FILE__ strings for the kernel profiler. Mergeable strings, so each distinct
     string is stored once however many events reference it. .tt_event_descriptor_meta holds VMAs into here,
     which the host rebases by this section's sh_addr. (INFO) strips SHF_ALLOC, so the section
     never enters a PT_LOAD and costs no device memory. */
  .tt_event_descriptor_str TT_EVENT_DESCRIPTOR_STR_VMA (INFO) :
  {
    __tt_event_descriptor_str_start = .;
    KEEP(*(.tt_event_descriptor_str))
    __tt_event_descriptor_str_end = .;
    . = ALIGN(4);
  }

  /* Observability event descriptors: a fixed-stride array of 16-byte {descriptor_id, name_ptr, file_ptr, line}
     records emitted by TT_EVENT_DESCRIPTOR_DEFINE_ID (hostdev/observability_event_descriptor.h), which the host walks
     by that stride. (INFO) for the same reason as above. */
  .tt_event_descriptor_meta TT_EVENT_DESCRIPTOR_META_VMA (INFO) :
  {
    __tt_event_descriptor_meta_start = .;
    KEEP(*(.tt_event_descriptor_meta))
    __tt_event_descriptor_meta_end = .;
    . = ALIGN(4);
  }

#if defined(TYPE_FIRMWARE) || (defined(COMPILE_FOR_NCRISC) && defined(ARCH_WORMHOLE))
  .text TEXT_START :
#else
  .text __fw_export_text_end :
#endif
  {
#if defined(TYPE_KERNEL) && defined(COMPILE_FOR_NCRISC)
    __kernel_text_start = ABSOLUTE(.);
#endif
    *(.start)
    *(.text.unlikely .text.*_unlikely .text.unlikely.*)
    *(.text.exit .text.exit.*)
    *(.text.startup .text.startup.*)
    *(.text.hot .text.hot.*)
    *(.text .stub .text.* .gnu.linkonce.t.*)
    /* .gnu.warning sections are handled specially by elf32.em.  */
    *(.gnu.warning)
    . = ALIGN(4);
  } :text
  .empty.init.fini :
  {
    /* Our elf loader checks that .empty* sections are empty, and
       can give a helpful error, rather than an ASSERT here.  */
    KEEP (*(.init .fini))
  } :text

/* Finish off the text area.  */
#if defined(TYPE_FIRMWARE)
/* Need separation between end of firmware and start of kernel, so that
   they don't share unflushable i$ cache lines.  */
#if defined(COMPILE_FOR_IERISC) || defined(COMPILE_FOR_SUBORDINATE_IERISC) \
    || defined(COMPILE_FOR_MAIN_AERISC) || defined(COMPILE_FOR_SUBORDINATE_AERISC) \
    || defined(COMPILE_FOR_AERISC)
#define MEM_PAD MEM_IERISC_KERNEL_PAD
#else
#define MEM_PAD 0
#endif
/* FW must align to 16 byte boundary so kernel begins aligned to meet noc alignment constraints */
  . = ALIGN(ABSOLUTE(.) + MEM_PAD, 16);
  __fw_export_text_end = ABSOLUTE(.);
#else
#if defined(KERNEL_INIT_CODE)
  /* Read-only images that compiler-generated start-up code copies from. Read where the kernel is
     loaded, like the image of .data.  */
  .tt_init_image : ALIGN(4)
  {
    *(.tt_init_image .tt_init_image.*)
  } :text
  /* The loader relocates references to this symbol only if it belongs to a section of the text
     segment (llrt/tt_elffile.cpp). The linker gives a symbol that is defined between sections to the
     section before it, but to the section after it if `.` has been assigned outside an output section
     since the previous section. So the alignment is in the symbol's value, not a `. = ALIGN(4);` in
     front of it.  */
  __kernel_data_lma = ALIGN(., 4);
#else
  __kernel_data_lma = .;
#endif
#endif

/* Begin the data area.  */
#if defined(TYPE_FIRMWARE)
  PROVIDE(__global_pointer$ = DATA_START + 0x7f0);
  .data DATA_START :
#define SECTION(NEW, PREV) NEW :
#else
  /* Where firmware ended. */
  .data __fw_export_ldm_end : AT(__kernel_data_lma)
/* We can't rely on the linker's LMA computation because that fails when data is before text.  */
#define SECTION(NEW, PREV) NEW : AT(LOADADDR(PREV) + (ADDR(NEW) - ADDR(PREV)))
#endif
  {
     __ldm_data_start = .;
     *(.rodata .rodata.* .gnu.linkonce.r.*)
     *(.rodata1)

    *(.dynamic)
    *(.data.rel.ro.local* .gnu.linkonce.d.rel.ro.local.*) *(.data.rel.ro .data.rel.ro.* .gnu.linkonce.d.rel.ro.*)

    *(.srodata.cst16) *(.srodata.cst8) *(.srodata.cst4) *(.srodata.cst2) *(.srodata .srodata.*)
    *(.sdata .sdata.* .gnu.linkonce.s.*)
    *(.sdata2 .sdata2.* .gnu.linkonce.s2.*)

    *(.data .data.* .gnu.linkonce.d.*)
    *(.data1)

    *(.got.plt) *(.igot.plt) *(.got) *(.igot)
    . = ALIGN(4);
    __ldm_data_end = .;
  } :data
  SECTION(.empty.ctors.dtors, .data)
  {
    /* We don't use .ctors/.dtors either (this still isn't the '90s), make sure there aren't any.  */
    KEEP (*(.ctors .ctors.* .dtors .dtors.*))
  } :data
  SECTION(.empty.init_array.fini_array, .empty.ctors.dtors)
  {
    /* We don't support global static constructors or destructors. make sure there aren't any.  */
    KEEP (*(.preinit_array))
    KEEP (*(SORT_BY_INIT_PRIORITY(.init_array.*)))
    KEEP (*(.init_array))
    KEEP (*(SORT_BY_INIT_PRIORITY(.fini_array.*)))
    KEEP (*(.fini_array))
  } :data
#if defined(KERNEL_INIT_CODE)
  /* Objects that compiler-generated start-up code initialises. Nothing is loaded for them. The load
     address continues .data's as .bss's does: the loader requires that of the segment when .data is
     empty.  */
  .tt_init_data (NOLOAD) : AT(LOADADDR(.empty.init_array.fini_array) + (ADDR(.tt_init_data) - ADDR(.empty.init_array.fini_array))) ALIGN(4)
  {
    *(.sbss.tt_init_code .sbss.tt_init_code.*)
    *(.bss.tt_init_code .bss.tt_init_code.*)
  } :data
#endif
  SECTION(.bss, .empty.init_array.fini_array) ALIGN(4)
  {
    __ldm_bss_start = .;
    *(.sbss2 .sbss2.* .gnu.linkonce.sb2.*)
    *(.dynsbss)
    *(.sbss .sbss.* .gnu.linkonce.sb.*)
    *(.scommon)
    *(.dynbss)
    *(.bss .bss.* .gnu.linkonce.b.*)
    *(COMMON)
    . = ALIGN(4);
    __ldm_bss_end = .;
  } :data

  . = ALIGN(ABSOLUTE(.), 16);
#ifdef TYPE_FIRMWARE
  __fw_export_ldm_end = ABSOLUTE(.);
#endif
#if !defined(COMPILE_FOR_MAIN_AERISC)
#ifdef TYPE_FIRMWARE
  __stack_top = DATA_START + DATA_SIZE;
#else
  __stack_base = .;
#endif
#endif

  /* The loader uses this data to trim segments and check for size overflows.
     SEGMENT_ADDR:TRIM_BOUND:SIZE_LIMIT */
  .segments 0 (INFO) :
  {
    LONG(ADDR(.text)) LONG(ADDR(.text))
    LONG(TEXT_SIZE
#if defined(TYPE_KERNEL) && !(defined(COMPILE_FOR_NCRISC) && defined(ARCH_WORMHOLE)) \
    && !defined(COMPILE_FOR_AERISC) && !defined(COMPILE_FOR_SUBORDINATE_AERISC) \
    && !defined(COMPILE_FOR_MAIN_AERISC)
         - (__fw_export_text_end - TEXT_START)
#endif
         )
   LONG(ADDR(.data)) LONG(ADDR(.data)) LONG(DATA_SIZE - STACK_MIN_SIZE
#if defined(TYPE_KERNEL)
         - (__fw_export_ldm_end - DATA_START)
#endif
         )
  }

#if defined(KERNEL_INIT_CODE)
  /* For the kernel build (jit_build/kernel_init_leftover.cpp), not loaded: the layout of this section
     (1), then the bytes of .data and of .bss, which compiler-generated start-up code does not set
     up. trisck.cc adds one more word when the kernel's start-up code is of that kind.  */
  .tt_init_info 0 (INFO) :
  {
    LONG(1)
    LONG(__ldm_data_end - __ldm_data_start) LONG(__ldm_bss_end - __ldm_bss_start)
    KEEP(*(.tt_init_info))
  }
#endif

  .riscv.attributes 0 : { *(.riscv.attributes) } :attributes

  /* Stabs debugging sections.  */
  .stab          0 : { *(.stab) }
  .stabstr       0 : { *(.stabstr) }
  .stab.excl     0 : { *(.stab.excl) }
  .stab.exclstr  0 : { *(.stab.exclstr) }
  .stab.index    0 : { *(.stab.index) }
  .stab.indexstr 0 : { *(.stab.indexstr) }
  .comment       0 : { *(.comment) }
  /* DWARF debug sections.
     Symbols in the DWARF debugging sections are relative to the beginning
     of the section so we begin them at 0.  */
  /* DWARF 1 */
  .debug          0 : { *(.debug) }
  .line           0 : { *(.line) }
  /* GNU DWARF 1 extensions */
  .debug_srcinfo  0 : { *(.debug_srcinfo) }
  .debug_sfnames  0 : { *(.debug_sfnames) }
  /* DWARF 1.1 and DWARF 2 */
  .debug_aranges  0 : { *(.debug_aranges) }
  .debug_pubnames 0 : { *(.debug_pubnames) }
  /* DWARF 2 */
  .debug_info     0 : { *(.debug_info .gnu.linkonce.wi.*) }
  .debug_abbrev   0 : { *(.debug_abbrev) }
  .debug_line     0 : { *(.debug_line .debug_line.* .debug_line_end ) }
  .debug_frame    0 : { *(.debug_frame) }
  .debug_str      0 : { *(.debug_str) }
  .debug_loc      0 : { *(.debug_loc) }
  .debug_macinfo  0 : { *(.debug_macinfo) }
  /* SGI/MIPS DWARF 2 extensions */
  .debug_weaknames 0 : { *(.debug_weaknames) }
  .debug_funcnames 0 : { *(.debug_funcnames) }
  .debug_typenames 0 : { *(.debug_typenames) }
  .debug_varnames  0 : { *(.debug_varnames) }
  /* DWARF 3 */
  .debug_pubtypes 0 : { *(.debug_pubtypes) }
  .debug_ranges   0 : { *(.debug_ranges) }
  /* DWARF Extension.  */
  .debug_macro    0 : { *(.debug_macro) }
  .debug_addr     0 : { *(.debug_addr) }
  .gnu.attributes 0 : { KEEP (*(.gnu.attributes)) }
  /DISCARD/ : { *(.note.GNU-stack) *(.gnu_debuglink) *(.gnu.lto_*) }

  /* These are all things that used to have an output section, but were deleted for Tensix. */
  /DISCARD/ : {
        *(.interp)
        *(.note.gnu.build-id)
        *(.hash)
        *(.gnu.hash)
        *(.dynsym)
        *(.dynstr)
        *(.gnu.version)
        *(.gnu.version_d)
        *(.gnu.version_r)
        *(.rela.init)
        *(.rela.text .rela.text.* .rela.gnu.linkonce.t.*)
        *(.rela.fini)
        *(.rela.rodata .rela.rodata.* .rela.gnu.linkonce.r.*)
        *(.rela.data.rel.ro .rela.data.rel.ro.* .rela.gnu.linkonce.d.rel.ro.*)
        *(.rela.data .rela.data.* .rela.gnu.linkonce.d.*)
        *(.rela.tdata .rela.tdata.* .rela.gnu.linkonce.td.*)
        *(.rela.tbss .rela.tbss.* .rela.gnu.linkonce.tb.*)
        *(.rela.ctors)
        *(.rela.dtors)
        *(.rela.got)
        *(.rela.sdata .rela.sdata.* .rela.gnu.linkonce.s.*)
        *(.rela.sbss .rela.sbss.* .rela.gnu.linkonce.sb.*)
        *(.rela.sdata2 .rela.sdata2.* .rela.gnu.linkonce.s2.*)
        *(.rela.sbss2 .rela.sbss2.* .rela.gnu.linkonce.sb2.*)
        *(.rela.bss .rela.bss.* .rela.gnu.linkonce.b.*)
        *(.rela.iplt)
        *(.rela.plt)
        *(.plt)
        *(.iplt)
        *(.eh_frame_hdr) *(.eh_frame_entry .eh_frame_entry.*)
        *(.eh_frame) *(.eh_frame.*)
        *(.gcc_except_table .gcc_except_table.*)
        *(.gnu_extab*)
        *(.exception_ranges .exception_ranges*)
        *(.eh_frame) *(.eh_frame.*)
        *(.gnu_extab)
        *(.gcc_except_table .gcc_except_table.*)
        *(.exception_ranges .exception_ranges*)
        *(.tdata .tdata.* .gnu.linkonce.td.*)
        *(.tbss .tbss.* .gnu.linkonce.tb.*) *(.tcommon)
        *(.jcr)
        *(.got.plt) *(.igot.plt) *(.got) *(.igot)
  }
}

#if defined(COMPILE_FOR_TRISC) || defined(COMPILE_FOR_BRISC)
/* Tensix memory mapped devices (also visible from brisc). */
/* TODO delete when transition complete  */
PROVIDE(__instrn_buffer = 0xFFE40000);
#endif
