#pragma once
#include <cstring>
#include <initializer_list>
#include <map>
#include <set>
#include <string>

// A trailing dot releases a family prefix. All other requests name one buffer.
inline bool scratchNameMatches(const std::string& name, std::initializer_list<const char*> names) {
  for (const char* p : names) {
    const auto len = std::strlen(p);
    if (len && p[len - 1] == '.' ? !name.compare(0, len, p) : name == p) return true;
  }
  return false;
}

// Either release path may free a slot by any of its aliases, unless a graph
// captured that slot. Then the release must include every alias.
inline std::set<std::string> scratchSlotsToRelease(std::initializer_list<const char*> names,
                                                  const std::map<std::string, int>& aliases,
                                                  const std::set<int>& captured) {
  std::set<std::string> slots, kept;
  for (const auto& [name, k] : aliases) {
    if (scratchNameMatches(name, names)) slots.insert("slot." + std::to_string(k));
    else if (captured.count(k)) kept.insert("slot." + std::to_string(k));
  }
  for (const auto& k : kept) slots.erase(k);
  return slots;
}
