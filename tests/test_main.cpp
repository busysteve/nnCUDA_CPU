#include <cstdio>
#include <cstring>

int test_shapes();
int test_gradients();
int test_checkpoint();
int test_mnist();
int test_bf16();
int test_split();

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: nn_tests shapes|grads|ckpt|mnist|bf16|split\n");
    return 1;
  }
  if (std::strcmp(argv[1], "shapes") == 0) return test_shapes();
  if (std::strcmp(argv[1], "grads") == 0) return test_gradients();
  if (std::strcmp(argv[1], "ckpt") == 0) return test_checkpoint();
  if (std::strcmp(argv[1], "mnist") == 0) return test_mnist();
  if (std::strcmp(argv[1], "bf16") == 0) return test_bf16();
  if (std::strcmp(argv[1], "split") == 0) return test_split();
  std::fprintf(stderr, "usage: nn_tests shapes|grads|ckpt|mnist|bf16|split\n");
  return 1;
}
