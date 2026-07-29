
#include "cmath"
#include <span>

namespace math {
inline float relu(float input) {
	return std::fmax(input, 0.0f);
}

inline void softmax(std::span<float> input) {
}

inline float randf() {
	return (double)rand() / (double)(RAND_MAX + 1);
}

} // namespace math
