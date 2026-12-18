"""Constants shared with kernels/fused_common.hpp (keep in sync)."""
TRACE_WORDS_PER_RISC = 64
TRACE_WORDS_PER_CORE = 5 * TRACE_WORDS_PER_RISC
DEST_WORDS = 12  # ncf::Dest
JOB_WORDS = 12  # ncf::streamer::Job
SEG_WORDS = 6  # streamer reader segment
SEM_ID_LIMIT = 1024  # a semaphore field below this is a program semaphore id, else an L1 address
PACKET_WORDS = 6
