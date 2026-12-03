// Minimal test harness: no external dependency (GoogleTest is not installed and
// the box may be offline). CHECK reports the line and keeps going; main returns
// the failure count.
#pragma once
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace mitest {
inline int& failures() {
  static int n = 0;
  return n;
}
inline std::vector<std::pair<std::string, std::function<void()>>>& registry() {
  static std::vector<std::pair<std::string, std::function<void()>>> r;
  return r;
}
struct Reg {
  Reg(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); }
};
}  // namespace mitest

#define TEST(name)                              \
  static void name();                           \
  static ::mitest::Reg reg_##name(#name, name); \
  static void name()
#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      ++::mitest::failures();                                                        \
      std::fprintf(stderr, "  CHECK failed %s:%d  %s\n", __FILE__, __LINE__, #cond); \
    }                                                                                \
  } while (0)
#define CHECK_THROWS(expr) \
  do {                     \
    bool t_ = false;       \
    try {                  \
      (void)(expr);        \
    } catch (...) {        \
      t_ = true;           \
    }                      \
    CHECK(t_);             \
  } while (0)

#ifdef MITEST_MAIN
int main() {
  for (auto& [name, fn] : mitest::registry()) {
    int before = mitest::failures();
    fn();
    std::printf("[%s] %s\n", mitest::failures() == before ? " ok " : "FAIL", name.c_str());
  }
  std::printf("%zu tests, %d failed checks\n", mitest::registry().size(), mitest::failures());
  return mitest::failures() ? 1 : 0;
}
#endif
