#ifdef LLAMA_CHIRAL_OFFLINE
#include "chiral-solver.h"
#include <cstring>
#endif

int llama_quantize(int argc, char ** argv);

int main(int argc, char ** argv) {
#ifdef LLAMA_CHIRAL_OFFLINE
    if (argc > 1 && std::strcmp(argv[1], "--chiral-refine") == 0) {
        return chiral::refine(argc, argv);
    }
#endif
    return llama_quantize(argc, argv);
}
