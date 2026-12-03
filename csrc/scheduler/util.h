// Error tiers (same split as the TokenSpeed scheduler we borrow from):
//   expected outcome  -> std::optional / bool
//   caller misuse     -> Require()  (throws, safe before any mutation)
//   corrupted ledger  -> MI_FATAL() (aborts: never continue on a torn ledger)
#pragma once
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace miniinfer {

[[noreturn]] inline void FatalFail(const char* msg, const char* file, int line) noexcept {
  std::fprintf(stderr, "FATAL %s:%d %s\n", file, line, msg);
  std::abort();
}
inline void Require(bool ok, const char* msg) {
  if (!ok)
    throw std::invalid_argument(msg);
}

}  // namespace miniinfer

#define MI_FATAL(cond, msg)                            \
  do {                                                 \
    if (!(cond))                                       \
      ::miniinfer::FatalFail(msg, __FILE__, __LINE__); \
  } while (0)
