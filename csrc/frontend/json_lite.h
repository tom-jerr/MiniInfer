#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace miniinfer::fe {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue, std::less<>>;

struct JsonValue {
  using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, JsonArray, JsonObject>;
  Variant data = nullptr;

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
  bool is_bool() const { return std::holds_alternative<bool>(data); }
  bool is_int() const { return std::holds_alternative<int64_t>(data); }
  bool is_number() const { return is_int() || std::holds_alternative<double>(data); }
  bool is_string() const { return std::holds_alternative<std::string>(data); }
  bool is_array() const { return std::holds_alternative<JsonArray>(data); }
  bool is_object() const { return std::holds_alternative<JsonObject>(data); }

  bool as_bool(bool def = false) const { return is_bool() ? std::get<bool>(data) : def; }
  int64_t as_int(int64_t def = 0) const {
    if (is_int())
      return std::get<int64_t>(data);
    if (std::holds_alternative<double>(data))
      return static_cast<int64_t>(std::get<double>(data));
    return def;
  }
  double as_double(double def = 0.0) const {
    if (std::holds_alternative<double>(data))
      return std::get<double>(data);
    if (is_int())
      return static_cast<double>(std::get<int64_t>(data));
    return def;
  }
  const std::string& as_string() const {
    static const std::string kEmpty;
    return is_string() ? std::get<std::string>(data) : kEmpty;
  }
  const JsonArray& as_array() const {
    static const JsonArray kEmpty;
    return is_array() ? std::get<JsonArray>(data) : kEmpty;
  }
  const JsonObject& as_object() const {
    static const JsonObject kEmpty;
    return is_object() ? std::get<JsonObject>(data) : kEmpty;
  }

  const JsonValue* get(std::string_view key) const {
    if (!is_object())
      return nullptr;
    const auto& obj = std::get<JsonObject>(data);
    auto it = obj.find(key);
    return (it == obj.end()) ? nullptr : &it->second;
  }
};

// Minimal RFC 8259 recursive-descent JSON parser (depth-bounded against stack overflow).
class JsonParser {
 public:
  static std::optional<JsonValue> parse(std::string_view input) {
    JsonParser p(input);
    p.skip_ws();
    auto v = p.parse_value(0);
    if (!v)
      return std::nullopt;
    p.skip_ws();
    if (p.pos_ != p.s_.size())
      return std::nullopt;
    return v;
  }

 private:
  explicit JsonParser(std::string_view s) : s_(s) {}

  static constexpr int kMaxDepth = 64;

  void skip_ws() {
    while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
      ++pos_;
    }
  }

  std::optional<JsonValue> parse_value(int depth) {
    if (depth > kMaxDepth || pos_ >= s_.size())
      return std::nullopt;
    char c = s_[pos_];
    if (c == '{')
      return parse_object(depth + 1);
    if (c == '[')
      return parse_array(depth + 1);
    if (c == '"') {
      auto str = parse_string();
      if (!str)
        return std::nullopt;
      return JsonValue{std::move(*str)};
    }
    if (c == 't' && s_.substr(pos_, 4) == "true") {
      pos_ += 4;
      return JsonValue{true};
    }
    if (c == 'f' && s_.substr(pos_, 5) == "false") {
      pos_ += 5;
      return JsonValue{false};
    }
    if (c == 'n' && s_.substr(pos_, 4) == "null") {
      pos_ += 4;
      return JsonValue{nullptr};
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number();
    }
    return std::nullopt;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  std::optional<uint32_t> parse_hex4() {
    if (pos_ + 4 > s_.size())
      return std::nullopt;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') {
        v |= static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        v |= static_cast<uint32_t>(10 + c - 'a');
      } else if (c >= 'A' && c <= 'F') {
        v |= static_cast<uint32_t>(10 + c - 'A');
      } else {
        return std::nullopt;
      }
    }
    return v;
  }

  std::optional<std::string> parse_string() {
    if (pos_ >= s_.size() || s_[pos_] != '"')
      return std::nullopt;
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"')
        return out;
      if (static_cast<unsigned char>(c) < 0x20)
        return std::nullopt;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= s_.size())
        return std::nullopt;
      char esc = s_[pos_++];
      switch (esc) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          auto cp = parse_hex4();
          if (!cp)
            return std::nullopt;
          if (*cp >= 0xD800 && *cp <= 0xDBFF) {
            // Surrogate pair.
            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
              return std::nullopt;
            }
            pos_ += 2;
            auto low = parse_hex4();
            if (!low || *low < 0xDC00 || *low > 0xDFFF)
              return std::nullopt;
            uint32_t full = 0x10000 + (((*cp - 0xD800) << 10) | (*low - 0xDC00));
            append_utf8(out, full);
          } else {
            append_utf8(out, *cp);
          }
          break;
        }
        default:
          return std::nullopt;
      }
    }
    return std::nullopt;
  }

  std::optional<JsonValue> parse_number() {
    size_t start = pos_;
    if (s_[pos_] == '-')
      ++pos_;
    if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      return std::nullopt;
    }
    if (s_[pos_] == '0') {
      ++pos_;
    } else {
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    bool is_float = false;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        return std::nullopt;
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-'))
        ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        return std::nullopt;
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    std::string token(s_.substr(start, pos_ - start));
    try {
      if (is_float)
        return JsonValue{std::stod(token)};
      return JsonValue{static_cast<int64_t>(std::stoll(token))};
    } catch (...) {
      return std::nullopt;
    }
  }

  std::optional<JsonValue> parse_array(int depth) {
    ++pos_;  // '['
    JsonArray arr;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      return JsonValue{std::move(arr)};
    }
    while (pos_ < s_.size()) {
      skip_ws();
      auto v = parse_value(depth);
      if (!v)
        return std::nullopt;
      arr.push_back(std::move(*v));
      skip_ws();
      if (pos_ >= s_.size())
        return std::nullopt;
      if (s_[pos_] == ']') {
        ++pos_;
        return JsonValue{std::move(arr)};
      }
      if (s_[pos_] != ',')
        return std::nullopt;
      ++pos_;
    }
    return std::nullopt;
  }

  std::optional<JsonValue> parse_object(int depth) {
    ++pos_;  // '{'
    JsonObject obj;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      return JsonValue{std::move(obj)};
    }
    while (pos_ < s_.size()) {
      skip_ws();
      auto key = parse_string();
      if (!key)
        return std::nullopt;
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':')
        return std::nullopt;
      ++pos_;
      skip_ws();
      auto val = parse_value(depth);
      if (!val)
        return std::nullopt;
      obj.insert_or_assign(std::move(*key), std::move(*val));
      skip_ws();
      if (pos_ >= s_.size())
        return std::nullopt;
      if (s_[pos_] == '}') {
        ++pos_;
        return JsonValue{std::move(obj)};
      }
      if (s_[pos_] != ',')
        return std::nullopt;
      ++pos_;
    }
    return std::nullopt;
  }

  std::string_view s_;
  size_t pos_ = 0;
};

// Compact JSON serializer (used for tool arguments and raw JSON values).
inline void json_stringify_into(const JsonValue& v, std::string& out) {
  static constexpr char kHex[] = "0123456789abcdef";
  auto write_str = [&](std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
      switch (c) {
        case '"':
          out.append("\\\"");
          break;
        case '\\':
          out.append("\\\\");
          break;
        case '\b':
          out.append("\\b");
          break;
        case '\f':
          out.append("\\f");
          break;
        case '\n':
          out.append("\\n");
          break;
        case '\r':
          out.append("\\r");
          break;
        case '\t':
          out.append("\\t");
          break;
        default:
          if (c < 0x20) {
            out.append("\\u00");
            out.push_back(kHex[(c >> 4) & 0x0F]);
            out.push_back(kHex[c & 0x0F]);
          } else {
            out.push_back(static_cast<char>(c));
          }
      }
    }
    out.push_back('"');
  };

  if (v.is_null()) {
    out.append("null");
  } else if (v.is_bool()) {
    out.append(v.as_bool() ? "true" : "false");
  } else if (v.is_int()) {
    out.append(std::to_string(v.as_int()));
  } else if (std::holds_alternative<double>(v.data)) {
    out.append(std::to_string(std::get<double>(v.data)));
  } else if (v.is_string()) {
    write_str(v.as_string());
  } else if (v.is_array()) {
    out.push_back('[');
    const auto& arr = v.as_array();
    for (size_t i = 0; i < arr.size(); ++i) {
      if (i > 0)
        out.push_back(',');
      json_stringify_into(arr[i], out);
    }
    out.push_back(']');
  } else if (v.is_object()) {
    out.push_back('{');
    const auto& obj = v.as_object();
    bool first = true;
    for (const auto& [k, val] : obj) {
      if (!first)
        out.push_back(',');
      first = false;
      write_str(k);
      out.push_back(':');
      json_stringify_into(val, out);
    }
    out.push_back('}');
  }
}

inline std::string json_stringify(const JsonValue& v) {
  std::string out;
  json_stringify_into(v, out);
  return out;
}

}  // namespace miniinfer::fe
