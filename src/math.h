
#include "cmath"

namespace math {
inline float relu(float input) {
	return std::fmax(input, 0.0f);
}
} // namespace math
