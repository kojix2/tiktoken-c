project('tiktoken-c-examples', ['c', 'cpp'],
  default_options: ['c_std=c11', 'cpp_std=c++11'])

if host_machine.system() == 'windows'
  target = get_option('prefer_static') ? 'static' : 'tiktoken-c'
  tiktoken = dependency('tiktoken-c', method: 'cmake', modules: ['tiktoken-c::' + target])
else
  package = get_option('prefer_static') ? 'tiktoken-c-static' : 'tiktoken-c'
  # The static module names the archive directly and uses the usual system runtime.
  tiktoken = dependency(package, method: 'pkg-config', static: false)
endif

c_example = executable('count-tokens-c', 'count_tokens.c', dependencies: tiktoken)
cpp_example = executable('count-tokens-cpp', 'count_tokens.cpp', dependencies: tiktoken)
test('count-tokens-c', c_example)
test('count-tokens-cpp', cpp_example)
