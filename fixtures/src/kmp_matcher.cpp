#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace algo {

std::vector<int> build_lps_table(const std::string& pattern) {
    std::vector<int> lps(pattern.size(), 0);
    int len = 0;
    for (size_t i = 1; i < pattern.size();) {
        if (pattern[i] == pattern[len]) {
            lps[i++] = ++len;
        } else if (len != 0) {
            len = lps[len - 1];
        } else {
            lps[i++] = 0;
        }
    }
    return lps;
}

// KMP 字符串匹配实现：修复 pattern 为空或索引越界导致的 out_of_range 报错
int kmp_string_match(const std::string& text, const std::string& pattern) {
    if (pattern.empty()) {
        throw std::invalid_argument("KMP pattern must not be empty");
    }
    auto lps = build_lps_table(pattern);
    size_t i = 0;
    size_t j = 0;
    while (i < text.size()) {
        if (text.at(i) == pattern.at(j)) {
            ++i;
            ++j;
            if (j == pattern.size()) {
                return static_cast<int>(i - j);
            }
        } else if (j != 0) {
            j = static_cast<size_t>(lps.at(j - 1));
        } else {
            ++i;
        }
    }
    return -1;
}

}  // namespace algo
