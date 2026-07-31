#include "SDL3/SDL_keyboard.h"
#include "SDL3/SDL_mouse.h"
#include "SDL3/SDL_render.h"
#include "SDL3/SDL_scancode.h"
#include "SDL3/SDL_video.h"
#include "draw.h"
#include "io.h"
#include "neural_network.h"
#include "processing.h"
#include "train.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <iostream>
#include <memory.h>

int main(int argc, char *argv[]) {

	if (!SDL_Init(SDL_INIT_VIDEO)) {
		std::cout << "SDL_Init failed: " << SDL_GetError() << "\n";
		return 1;
	}

	int width = 960;
	int height = 960;

	std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)>
	    window{nullptr, SDL_DestroyWindow};
	std::unique_ptr<SDL_Renderer, decltype(&SDL_DestroyRenderer)> renderer{nullptr, SDL_DestroyRenderer};

	{
		SDL_Window *w;
		SDL_Renderer *r;

		if (!SDL_CreateWindowAndRenderer("Window", width, height, SDL_WINDOW_RESIZABLE, &w, &r)) {
			std::cout << "Window/Renderer creation fail: " << SDL_GetError() << "\n";
			return 1;
		}
		window.reset(w);
		renderer.reset(r);
	}

	Renderer r = {
	    renderer.get(),
	    width,
	    height,
	};

	NeuralNetwork nn = NeuralNetwork{};
	load(nn);

	nn.print_current_network();

	std::array<float, NUM_INPUTS> inp = {};

	bool last_space_state = false;
	while (true) {

		SDL_Event event;
		SDL_AppResult result;

		while (SDL_PollEvent(&event)) {
			if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
				SDL_Quit();
				return 0;
			}
		}

		SDL_GetWindowSizeInPixels(window.get(), &r.width, &r.height);

		float x;
		float y;
		SDL_MouseButtonFlags mouse_state = SDL_GetMouseState(&x, &y);

		const bool *key_states = SDL_GetKeyboardState(nullptr);

		int xx = std::floor((x / static_cast<float>(r.width)) * GRID_SIZE);
		int yy = std::floor((y / static_cast<float>(r.height)) * GRID_SIZE);

		xx = std::clamp(xx, 0, (int)GRID_SIZE - 1);
		yy = std::clamp(yy, 0, (int)GRID_SIZE - 1);

		if ((mouse_state & 0b1) == 0b1) {
			const float RADIUS = 1.5f;
			for (int dx = -RADIUS; dx <= RADIUS; dx++) {
				for (int dy = -RADIUS; dy <= RADIUS; dy++) {
					int px = std::clamp(xx + dx, 0, (int)GRID_SIZE - 1);
					int py = std::clamp(yy + dy, 0, (int)GRID_SIZE - 1);

					float d = std::sqrt((float)dx * (float)dx + (float)dy * (float)dy);
					// float strength = (float)RADIUS * 1.3f - std::sqrt((float)dx * (float)dx + (float)dy * (float)dy);
					// strength /= (float)RADIUS;
					// strength = std::clamp(strength, 0.0f, 1.0f);

					size_t pos = px + py * GRID_SIZE;
					float strength = d <= RADIUS ? 1.0f : 0.0f;
					inp[pos] = std::max(inp[pos], strength);
				}
			}
		}

		if (key_states[SDL_SCANCODE_R]) {
			inp = {};
		}

		if (key_states[SDL_SCANCODE_E]) {
			inp[xx + yy * GRID_SIZE] = 0.0f;
		}

		bool current_space_state = key_states[SDL_SCANCODE_SPACE];
		if (current_space_state && !last_space_state) {
			preprocess_grid(inp);
			std::array<float, NUM_OUTPUTS> outcome = nn.feed(inp);

			float max_x = 0.0f;
			int predicted_answer = -1;
			for (int i = 0; i < NUM_OUTPUTS; i++) {
				float x = outcome[i];
				std::cout << x << " ";
				if (x > max_x) {
					max_x = x;
					predicted_answer = i;
				}
			}

			std::cout << " # guessed " << predicted_answer << " with " << max_x * 100 << "% confidence\n";
		}
		last_space_state = current_space_state;

		draw_grid(inp, r);

		SDL_Delay(16);
	}
}
