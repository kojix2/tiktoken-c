# C and C++ API

Include `<tiktoken.h>`. The [header](../tiktoken.h) defines the signatures
and return values. Keep the header and library from the same release, since
the C ABI can change.

## Input and ownership

Pass NUL-terminated UTF-8 to text and model arguments. The first NUL byte
ends the string. In C++, pass `std::string::c_str()` or copy a
`std::string_view` or length-delimited buffer into a terminated `std::string`.

| Result | Ownership |
| --- | --- |
| `CoreBPE *` | Destroy with `tiktoken_destroy_corebpe()`. |
| Chat message handle | Destroy with `tiktoken_chat_message_destroy()`. |
| Token array or decoded text/bytes | Free with `tiktoken_free()`. |
| Version string, model name array, estimate source | Read-only and library-owned. Valid while the library is loaded. |

The [C++11 example](../examples/count_tokens.cpp) uses `std::unique_ptr` with
custom deleters for the three kinds of owned objects it receives.
Read-only encoding, counting, and decoding calls can share a `CoreBPE`
across threads. Destroy the handle after all calls using it finish.

## Tokenizers and models

Use `tiktoken_get_bpe_from_model()` for a model's tokenizer, or a constructor
such as `tiktoken_cl100k_base()` or `tiktoken_o200k_base()` to select an encoding
directly. Reuse the returned handle across inputs.
`tiktoken_get_bpe_from_model()` returns `NULL` on lookup failure.

`tiktoken_get_context_size()` returns `SIZE_MAX` if the context size is
unavailable. `tiktoken_get_tokenizer()` returns `TIKTOKEN_TOKENIZER_UNKNOWN`
on lookup failure. `tiktoken_model_names()` lists registered names and aliases.
Some other names can resolve through family matching or version estimates.
`tiktoken_model_estimated_from()` identifies a version estimate's source.

## Counting, encoding, and decoding

| Mode | Count | Encode |
| --- | --- | --- |
| Ordinary text | `tiktoken_corebpe_count_ordinary()` | `tiktoken_corebpe_encode_ordinary()` |
| Explicit list of permitted special tokens | `tiktoken_corebpe_count()` | `tiktoken_corebpe_encode()` |
| Recognize all special tokens | `tiktoken_corebpe_count_with_special_tokens()` | `tiktoken_corebpe_encode_with_special_tokens()` |

Check a count for `SIZE_MAX` before using it. For an upper bound, use
`tiktoken_corebpe_count_ordinary_up_to()`. It returns the exact count up to and
including the limit, or `SIZE_MAX` if the count exceeds the limit or the input is invalid.
See the [C counting example](../examples/count_tokens.c).

Encoding returns a `Rank` array with a separate token count. Empty input and
failure both return `NULL` with length zero. Decode accepts `(NULL, 0)` as an
empty token sequence. `tiktoken_corebpe_decode()` returns a NUL-terminated
UTF-8 string. Use `tiktoken_corebpe_decode_bytes()` for arbitrary bytes and
read its byte count. Successful empty decodes return a freeable result.
Byte decode returns `NULL` and sets the optional byte count to zero on error.

## Chat tokens

Construct each message with `tiktoken_chat_message_new()`, set its fields,
and pass an array of message handles. Setters report success with `true`.
Content, name, and refusal setters accept `NULL` to clear those fields.

`tiktoken_num_tokens_from_messages()` estimates chat token usage.
The completion helpers return remaining context capacity. Apply the model's
separate output limit when setting a generation cap. The counting and
capacity helpers return `SIZE_MAX` on error.
See the [chat example](../examples/count_chat_tokens.c).

For a logging-enabled build, `tiktoken_init_logger()` initializes logging
once.
