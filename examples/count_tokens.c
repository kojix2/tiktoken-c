#include <inttypes.h>
#include <stdio.h>
#include "tiktoken.h"

int main(void)
{
  const char *texts[] = {"Hello, world!", "One tokenizer can count many strings."};
  CoreBPE *bpe = tiktoken_get_bpe_from_model("gpt-4o");
  if (bpe == NULL)
  {
    fprintf(stderr, "Failed to load the tokenizer\n");
    return 1;
  }

  for (size_t i = 0; i < sizeof(texts) / sizeof(texts[0]); ++i)
  {
    size_t count = tiktoken_corebpe_count_ordinary(bpe, texts[i]);
    if (count == SIZE_MAX)
    {
      fprintf(stderr, "Failed to count tokens\n");
      tiktoken_destroy_corebpe(bpe);
      return 1;
    }
    printf("%" PRIuMAX " tokens in \"%s\"\n", (uintmax_t)count, texts[i]);
  }

  tiktoken_destroy_corebpe(bpe);
  return 0;
}
