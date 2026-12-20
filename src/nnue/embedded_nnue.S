/*
  The default network embedded in the binary: the zstd-compressed
  src/maskfish.nnue (NNUE_EMBEDDING, set by the Makefile when the file exists
  and embed=yes), or nothing (size 0). The file is read from the directory the
  assembler runs in: src/, or temp_builds/<arch>/ of a universal build, where
  the Makefile links it.

  Defines, for nnue/network.cpp (extern "C"):
    const unsigned char gEmbeddedNNUEData[];
    const unsigned int  gEmbeddedNNUESize;

  Keep this file in git: the pattern of .gitignore for '.s' files also
  matches '.S' where git ignores case (Windows, macOS), hence the exception
  for this file there.
*/

#if defined(__APPLE__) || (defined(_WIN32) && defined(__i386__))
    #define SYM(name) _##name
#else
    #define SYM(name) name
#endif

#if defined(__APPLE__)
    .section __TEXT,__const
#elif defined(_WIN32)
    .section .rdata,"dr"
#else
    .section .rodata
#endif

    .globl SYM(gEmbeddedNNUEData)
    .globl SYM(gEmbeddedNNUESize)

    .balign 64
SYM(gEmbeddedNNUEData):
#ifdef NNUE_EMBEDDING
    .incbin "maskfish.nnue"
#endif
1:
    .byte 0
    .balign 4
SYM(gEmbeddedNNUESize):
    .long 1b - SYM(gEmbeddedNNUEData)

#if defined(__ELF__)
    .type SYM(gEmbeddedNNUEData), %object
    .type SYM(gEmbeddedNNUESize), %object
    .size SYM(gEmbeddedNNUESize), 4
    .section .note.GNU-stack,"",%progbits
#endif
