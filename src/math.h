
#include "cmath"
#include <cmath>
#include <span>

namespace math {
inline float relu(float input) {
	return std::fmax(input, 0.0f);
}

inline void softmax(const std::span<float> input) {
	float sum = 0.0;
	for (float &x : input) {
		x = std::exp(x);
		sum += x;
	}
	for (float &x : input) {
		x /= sum;
	}
}

inline float randf() {
	return (double)rand() / (double)(RAND_MAX + 1);
}

} // namespace math
