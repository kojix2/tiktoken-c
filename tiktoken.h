/* https://github.com/kojix2/tiktoken-c */

#ifndef TIKTOKEN_C_H
#define TIKTOKEN_C_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* Each non-NULL input string must point to NUL-terminated UTF-8.
   The first NUL byte ends the string. For a buffer or string view, supply a
   copy with a terminator at the intended length. */

#ifdef __cplusplus
extern "C"
{
#endif

  /* A CoreBPE may be shared across threads for encoding, counting, and decoding.
     Destroy it after all calls using it have finished. */
  typedef void CoreBPE;
  typedef uint32_t Rank;

  typedef enum TiktokenTokenizer
  {
    TIKTOKEN_TOKENIZER_UNKNOWN = 0,
    TIKTOKEN_TOKENIZER_O200K_HARMONY = 1,
    TIKTOKEN_TOKENIZER_O200K_BASE = 2,
    TIKTOKEN_TOKENIZER_CL100K_BASE = 3,
    TIKTOKEN_TOKENIZER_P50K_BASE = 4,
    TIKTOKEN_TOKENIZER_R50K_BASE = 5,
    TIKTOKEN_TOKENIZER_P50K_EDIT = 6,
    TIKTOKEN_TOKENIZER_GPT2 = 7,
  } TiktokenTokenizer;

  typedef struct CChatCompletionRequestMessage CChatCompletionRequestMessage;

  const char *tiktoken_c_version(void);

#ifdef TIKTOKEN_C_ENABLE_LOGGING
  /* Initializes logging once. Repeated calls have no effect. */
  void tiktoken_init_logger(void);
#endif

  /* Returns the context size in tokens, or SIZE_MAX if unavailable. */
  size_t tiktoken_get_context_size(const char *model);

  /* Returns TIKTOKEN_TOKENIZER_UNKNOWN if tokenizer lookup fails. */
  TiktokenTokenizer tiktoken_get_tokenizer(const char *model);

  /* Returns an array of registered model names and aliases and writes its length
     to *count. Returns NULL if count is NULL. Otherwise, count must point to a
     writable size_t. The library owns the read-only array and its NUL-terminated
     strings. Both are valid while the library is loaded. */
  const char *const *tiktoken_model_names(size_t *count);

  /* Returns the NUL-terminated name of the model used for a version estimate.
     Returns NULL when no estimate applies or model is NULL or invalid UTF-8.
     The returned string is read-only and belongs to the library. It is valid
     while the library is loaded. */
  const char *tiktoken_model_estimated_from(const char *model);

  /* Returns a caller-owned message, or NULL for a NULL or invalid UTF-8 role. */
  CChatCompletionRequestMessage *tiktoken_chat_message_new(const char *role);

  /* Message setters and tiktoken_chat_message_add_tool_call return true on
     success or false on invalid input. The content, name, and refusal setters
     accept NULL to clear the corresponding field. */
  bool tiktoken_chat_message_set_role(CChatCompletionRequestMessage *message, const char *role);

  bool tiktoken_chat_message_set_content(CChatCompletionRequestMessage *message, const char *content);

  bool tiktoken_chat_message_set_name(CChatCompletionRequestMessage *message, const char *name);

  bool tiktoken_chat_message_set_function_call(CChatCompletionRequestMessage *message,
                                               const char *name,
                                               const char *arguments);

  void tiktoken_chat_message_clear_function_call(CChatCompletionRequestMessage *message);

  bool tiktoken_chat_message_add_tool_call(CChatCompletionRequestMessage *message,
                                           const char *name,
                                           const char *arguments);

  void tiktoken_chat_message_clear_tool_calls(CChatCompletionRequestMessage *message);

  bool tiktoken_chat_message_set_refusal(CChatCompletionRequestMessage *message,
                                         const char *refusal);

  void tiktoken_chat_message_destroy(CChatCompletionRequestMessage *message);

  /* Returns a caller-owned CoreBPE, or NULL if model lookup fails. */
  CoreBPE *tiktoken_get_bpe_from_model(const char *model);

  CoreBPE *tiktoken_r50k_base(void);

  CoreBPE *tiktoken_p50k_base(void);

  CoreBPE *tiktoken_p50k_edit(void);

  CoreBPE *tiktoken_cl100k_base(void);

  CoreBPE *tiktoken_o200k_base(void);

  CoreBPE *tiktoken_o200k_harmony(void);

  /* The tiktoken_corebpe_encode functions return caller-owned token arrays.
     Release them with tiktoken_free. They return NULL on failure or when the
     input encodes to zero tokens. When num_tokens is non-NULL, it receives
     the array length on success and zero in either NULL case. */
  Rank *tiktoken_corebpe_encode_ordinary(CoreBPE *ptr, const char *text, size_t *num_tokens);

  /* Returns the ordinary token count, or SIZE_MAX on invalid input. */
  size_t tiktoken_corebpe_count_ordinary(CoreBPE *ptr, const char *text);

  /* Returns the exact token count when it is at most limit. Special-token
     spellings count as ordinary text. Returns SIZE_MAX if the count exceeds
     limit, either pointer is NULL, or text is invalid UTF-8. The caller
     retains ownership of ptr and the NUL-terminated text. */
  size_t tiktoken_corebpe_count_ordinary_up_to(CoreBPE *ptr,
                                            const char *text,
                                            size_t limit);

  Rank *tiktoken_corebpe_encode(CoreBPE *ptr,
                                const char *text,
                                const char *const *allowed_special,
                                size_t allowed_special_len,
                                size_t *num_tokens);

  /* Returns the token count, or SIZE_MAX on invalid input or encoding failure. */
  size_t tiktoken_corebpe_count(CoreBPE *ptr,
                                const char *text,
                                const char *const *allowed_special,
                                size_t allowed_special_len);

  Rank *tiktoken_corebpe_encode_with_special_tokens(CoreBPE *ptr,
                                                    const char *text,
                                                    size_t *num_tokens);

  /* Returns the token count including special tokens, or SIZE_MAX on invalid input. */
  size_t tiktoken_corebpe_count_with_special_tokens(CoreBPE *ptr, const char *text);

  /* Returns a NUL-terminated UTF-8 string, or NULL on failure. Zero tokens,
     including (NULL, 0), yield an empty string. Free the string with tiktoken_free. */
  char *tiktoken_corebpe_decode(CoreBPE *ptr, const Rank *tokens, size_t num_tokens);

  /* Returns a byte buffer, or NULL on failure. Zero tokens, including (NULL, 0),
     yield a freeable buffer of length zero. When num_bytes is non-NULL, it
     receives the byte count on success and zero on failure. Free the buffer
     with tiktoken_free. */
  uint8_t *tiktoken_corebpe_decode_bytes(CoreBPE *ptr,
                                         const Rank *tokens,
                                         size_t num_tokens,
                                         size_t *num_bytes);

  /* Returns remaining context capacity after the prompt, or SIZE_MAX on failure.
     Apply the model's separate output limit when choosing a generation limit. */
  size_t tiktoken_get_text_completion_max_tokens(const char *model, const char *prompt);

  /* Returns an estimated chat token count, or SIZE_MAX on failure. */
  size_t tiktoken_num_tokens_from_messages(const char *model,
                                           uint32_t num_messages,
                 CChatCompletionRequestMessage *const *messages);

  /* Returns estimated remaining chat context capacity, or SIZE_MAX on failure.
     Apply the model's separate output limit when choosing a generation limit. */
  size_t tiktoken_get_chat_completion_max_tokens(const char *model,
                                                 uint32_t num_messages,
                   CChatCompletionRequestMessage *const *messages);

  void tiktoken_free(void *ptr);

  void tiktoken_destroy_corebpe(CoreBPE *ptr);

#ifdef __cplusplus
}
#endif

#endif
