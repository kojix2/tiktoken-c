#include <cstddef>
#include <iostream>
#include <memory>
#include <string>
#include "tiktoken.h"

int main()
{
  std::unique_ptr<CoreBPE, decltype(&tiktoken_destroy_corebpe)> bpe(
      tiktoken_get_bpe_from_model("gpt-4o"), tiktoken_destroy_corebpe);
  if (!bpe)
  {
    std::cerr << "Failed to load the tokenizer\n";
    return 1;
  }

  const std::string text = "Hello, world!";
  std::size_t count = 0;
  std::unique_ptr<Rank[], decltype(&tiktoken_free)> tokens(
      tiktoken_corebpe_encode_ordinary(bpe.get(), text.c_str(), &count), tiktoken_free);
  if (!tokens)
  {
    std::cerr << "Failed to encode text\n";
    return 1;
  }

  std::unique_ptr<char, decltype(&tiktoken_free)> decoded(
      tiktoken_corebpe_decode(bpe.get(), tokens.get(), count), tiktoken_free);
  if (!decoded || text != decoded.get())
  {
    std::cerr << "Failed to decode the original text\n";
    return 1;
  }

  std::cout << count << " tokens in \"" << decoded.get() << "\"\n";
  return 0;
}
