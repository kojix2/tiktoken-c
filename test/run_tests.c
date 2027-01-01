#include "../tiktoken.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct TestCase {
    const char *model;
    const char *text;
    const Rank *expected_tokens;
    size_t expected_len;
} TestCase;

typedef struct ModelMetadataCase {
    const char *model;
    size_t expected_context_size;
    TiktokenTokenizer expected_tokenizer;
} ModelMetadataCase;

static int print_tokens(const Rank *tokens, size_t len)
{
    size_t i;

    for (i = 0; i < len; i++)
    {
        if (i > 0)
        {
            printf(" ");
        }
        printf("%u", tokens[i]);
    }

    return 0;
}

static int run_test_case(const TestCase *test_case)
{
    CoreBPE *bpe;
    Rank *tokens;
    size_t token_count;
    size_t i;

    bpe = tiktoken_get_bpe_from_model(test_case->model);
    if (bpe == NULL)
    {
        fprintf(stderr, "Failed to load model: %s\n", test_case->model);
        return 1;
    }

    tokens = tiktoken_corebpe_encode_with_special_tokens(bpe, test_case->text, &token_count);
    if (tokens == NULL && test_case->expected_len != 0)
    {
        fprintf(stderr, "Encoding failed for model: %s\n", test_case->model);
        tiktoken_destroy_corebpe(bpe);
        return 1;
    }

    if (token_count != test_case->expected_len)
    {
        fprintf(stderr, "Length mismatch for %s\n", test_case->model);
        fprintf(stderr, "Expected: ");
        print_tokens(test_case->expected_tokens, test_case->expected_len);
        fprintf(stderr, "\nGot: ");
        print_tokens(tokens, token_count);
        fprintf(stderr, "\n");
        tiktoken_free(tokens);
        tiktoken_destroy_corebpe(bpe);
        return 1;
    }

    for (i = 0; i < token_count; i++)
    {
        if (tokens[i] != test_case->expected_tokens[i])
        {
            fprintf(stderr, "Token mismatch for %s at index %zu\n", test_case->model, i);
            fprintf(stderr, "Expected: ");
            print_tokens(test_case->expected_tokens, test_case->expected_len);
            fprintf(stderr, "\nGot: ");
            print_tokens(tokens, token_count);
            fprintf(stderr, "\n");
            tiktoken_free(tokens);
            tiktoken_destroy_corebpe(bpe);
            return 1;
        }
    }

    printf("Testing %s\n", test_case->model);
    printf("Expected: ");
    print_tokens(test_case->expected_tokens, test_case->expected_len);
    printf("\nGot: ");
    print_tokens(tokens, token_count);
    printf("\nTest passed successfully for %s\n", test_case->model);

    tiktoken_free(tokens);
    tiktoken_destroy_corebpe(bpe);
    return 0;
}

static int test_empty_round_trip(void)
{
    CoreBPE *bpe = tiktoken_cl100k_base();
    size_t num_tokens = 99;
    size_t num_bytes = 99;
    Rank *tokens;
    char *decoded;
    uint8_t *bytes;
    bool ok;

    if (bpe == NULL)
    {
        fprintf(stderr, "Failed to load cl100k_base for empty round trip\n");
        return 1;
    }
    tokens = tiktoken_corebpe_encode_ordinary(bpe, "", &num_tokens);
    if (tokens != NULL || num_tokens != 0)
    {
        fprintf(stderr, "Empty text should encode to NULL with zero tokens\n");
        tiktoken_free(tokens);
        tiktoken_destroy_corebpe(bpe);
        return 1;
    }

    decoded = tiktoken_corebpe_decode(bpe, tokens, num_tokens);
    bytes = tiktoken_corebpe_decode_bytes(bpe, tokens, num_tokens, &num_bytes);
    ok = decoded != NULL && decoded[0] == '\0' && bytes != NULL && num_bytes == 0;
    tiktoken_free(decoded);
    tiktoken_free(bytes);
    tiktoken_destroy_corebpe(bpe);

    if (!ok)
    {
        fprintf(stderr, "Empty token sequence should decode to empty text and bytes\n");
        return 1;
    }
    return 0;
}

static int check_failed_buffer(const char *operation, void *buffer, size_t len)
{
    bool ok = buffer == NULL && len == 0;
    tiktoken_free(buffer);
    if (!ok)
    {
        fprintf(stderr, "%s should return NULL and set the output length to zero (got %zu)\n",
                operation, len);
        return 1;
    }
    return 0;
}

static int test_failed_buffer_lengths(void)
{
    static const Rank invalid_token = UINT32_MAX;
    CoreBPE *bpe = tiktoken_cl100k_base();
    size_t len;
    void *buffer;
    int failed = 0;

    if (bpe == NULL)
    {
        fprintf(stderr, "Failed to load cl100k_base for output length checks\n");
        return 1;
    }
    len = 99;
    buffer = tiktoken_corebpe_encode_ordinary(bpe, "\xff", &len);
    failed |= check_failed_buffer("Ordinary encode with invalid UTF-8", buffer, len);
    len = 99;
    buffer = tiktoken_corebpe_encode(bpe, "hello", NULL, 1, &len);
    failed |= check_failed_buffer("Encode with a missing special-token list", buffer, len);
    len = 99;
    buffer = tiktoken_corebpe_encode_with_special_tokens(NULL, "hello", &len);
    failed |= check_failed_buffer("Encode with a NULL tokenizer", buffer, len);
    len = 99;
    buffer = tiktoken_corebpe_decode_bytes(bpe, &invalid_token, 1, &len);
    failed |= check_failed_buffer("Byte decode with an invalid token", buffer, len);
    len = 99;
    buffer = tiktoken_corebpe_decode_bytes(bpe, NULL, 1, &len);
    failed |= check_failed_buffer("Byte decode with a missing token array", buffer, len);
    tiktoken_destroy_corebpe(bpe);
    return failed;
}

static int test_count_ordinary_up_to(void)
{
    static const struct {
        const char *text;
        size_t limit;
        size_t expected;
    } cases[] = {
        {"hello world", 2, 2},
        {"hello world", 3, 2},
        {"hello world", 1, SIZE_MAX},
        {"hello world", SIZE_MAX, 2},
        {"", 0, 0},
        {"hello", 0, SIZE_MAX},
        {"<|endoftext|>", 1, SIZE_MAX},
        {NULL, 2, SIZE_MAX},
        {"\xff", 2, SIZE_MAX},
    };
    CoreBPE *bpe = tiktoken_cl100k_base();
    size_t i;

    if (bpe == NULL)
    {
        fprintf(stderr, "Failed to load cl100k_base for bounded counting\n");
        return 1;
    }
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        size_t count = tiktoken_corebpe_count_ordinary_up_to(bpe, cases[i].text, cases[i].limit);
        if (count != cases[i].expected)
        {
            fprintf(stderr, "Bounded count case %zu: expected %zu, got %zu\n",
                    i, cases[i].expected, count);
            tiktoken_destroy_corebpe(bpe);
            return 1;
        }
    }
    tiktoken_destroy_corebpe(bpe);

    if (tiktoken_corebpe_count_ordinary_up_to(NULL, "hello", 1) != SIZE_MAX)
    {
        fprintf(stderr, "Bounded count accepted a NULL tokenizer\n");
        return 1;
    }
    return 0;
}

static int test_model_names(void)
{
    size_t count = 0;
    const char *const *names = tiktoken_model_names(&count);
    bool found_gpt6 = false;
    bool found_gpt2_alias = false;
    size_t i;

    if (names == NULL || count == 0 || tiktoken_model_names(NULL) != NULL)
    {
        fprintf(stderr, "Model name list failed its return value checks\n");
        return 1;
    }
    for (i = 0; i < count; i++)
    {
        if (names[i] == NULL || names[i][0] == '\0')
        {
            fprintf(stderr, "Invalid model name at index %zu\n", i);
            return 1;
        }
        found_gpt6 |= strcmp(names[i], "gpt-6") == 0;
        found_gpt2_alias |= strcmp(names[i], "gpt-2") == 0;
    }
    if (!found_gpt6 || !found_gpt2_alias)
    {
        fprintf(stderr, "Model name list is missing a registered name or alias\n");
        return 1;
    }
    return 0;
}

static int test_model_estimated_from(void)
{
    const char *source = tiktoken_model_estimated_from("gpt-6.4-astra");

    if (source == NULL || strcmp(source, "gpt-6.3-astra") != 0)
    {
        fprintf(stderr, "Incorrect estimate source for gpt-6.4-astra\n");
        return 1;
    }
    if (tiktoken_model_estimated_from("gpt-6.3-astra") != NULL ||
        tiktoken_model_estimated_from("gpt-6.3-astra-2026-12-01") != NULL ||
        tiktoken_model_estimated_from("gpt-4o-prefix-only") != NULL ||
        tiktoken_model_estimated_from("cat-gpt") != NULL ||
        tiktoken_model_estimated_from("\xff") != NULL ||
        tiktoken_model_estimated_from(NULL) != NULL)
    {
        fprintf(stderr, "Unexpected estimate source for a name with no version estimate\n");
        return 1;
    }
    return 0;
}

int main(void)
{
    static const Rank gpt4_tokens[] = {40, 1097, 264, 8415, 13};
    static const Rank o200k_tokens[] = {40, 939, 261, 9059, 13};
    static const TestCase test_cases[] = {
        {"gpt-4", "I am a cat.", gpt4_tokens, sizeof(gpt4_tokens) / sizeof(gpt4_tokens[0])},
        {"gpt-4o", "I am a cat.", o200k_tokens, sizeof(o200k_tokens) / sizeof(o200k_tokens[0])},
        {"gpt-5", "I am a cat.", o200k_tokens, sizeof(o200k_tokens) / sizeof(o200k_tokens[0])},
        {"gpt-6", "I am a cat.", o200k_tokens, sizeof(o200k_tokens) / sizeof(o200k_tokens[0])},
        {"gpt-oss-20b", "I am a cat.", o200k_tokens, sizeof(o200k_tokens) / sizeof(o200k_tokens[0])},
        {"gpt-oss-120b", "I am a cat.", o200k_tokens, sizeof(o200k_tokens) / sizeof(o200k_tokens[0])},
    };
    static const ModelMetadataCase metadata_cases[] = {
        {"gpt-4", 8192, TIKTOKEN_TOKENIZER_CL100K_BASE},
        {"gpt-4-turbo", 128000, TIKTOKEN_TOKENIZER_CL100K_BASE},
        {"gpt-4o", 128000, TIKTOKEN_TOKENIZER_O200K_BASE},
        {"gpt-5", 400000, TIKTOKEN_TOKENIZER_O200K_BASE},
        {"gpt-5.6-sol", 1050000, TIKTOKEN_TOKENIZER_O200K_BASE},
        {"gpt-6", 1050000, TIKTOKEN_TOKENIZER_O200K_BASE},
        {"gpt2", 0, TIKTOKEN_TOKENIZER_GPT2},
        {"gpt-oss-20b", 131072, TIKTOKEN_TOKENIZER_O200K_HARMONY},
    };
    size_t i;

    printf("tiktoken_c version: %s\n", tiktoken_c_version());

    for (i = 0; i < sizeof(metadata_cases) / sizeof(metadata_cases[0]); i++)
    {
        const ModelMetadataCase *test_case = &metadata_cases[i];
        TiktokenTokenizer tokenizer = tiktoken_get_tokenizer(test_case->model);

        if (tokenizer != test_case->expected_tokenizer)
        {
            fprintf(stderr, "Tokenizer mismatch for %s: expected %d, got %d\n",
                    test_case->model,
                    (int)test_case->expected_tokenizer,
                    (int)tokenizer);
            return 1;
        }

        if (test_case->expected_context_size != 0)
        {
            size_t context_size = tiktoken_get_context_size(test_case->model);
            if (context_size != test_case->expected_context_size)
            {
                fprintf(stderr, "Context size mismatch for %s: expected %zu, got %zu\n",
                        test_case->model,
                        test_case->expected_context_size,
                        context_size);
                return 1;
            }
        }
    }

    for (i = 0; i < sizeof(test_cases) / sizeof(test_cases[0]); i++)
    {
        if (run_test_case(&test_cases[i]) != 0)
        {
            return 1;
        }
    }

    if (test_empty_round_trip() || test_failed_buffer_lengths() ||
        test_count_ordinary_up_to() || test_model_names() || test_model_estimated_from())
    {
        return 1;
    }

    printf("All tests passed successfully\n");
    return 0;
}
