#include "SDL3/SDL_render.h"
#include "neural_network.h"
#include "train.h"
#include <SDL3/SDL.h>
#include <iostream>
#include <memory.h>

int main(int argc, char *argv[]) {

	NeuralNetwork nn = NeuralNetwork{};

	nn.print_current_network();

	std::array<float, NUM_INPUTS> inp{};

	for (int i = 0; i < 100; i++) {

		for (float x : nn.feed(inp)) {
			std::cout << x << " ";
		}
		std::cout << "\n";

		std::array<float, NUM_OUTPUTS> outcome = nn.feed(inp);

		train_classification(4, outcome, nn);

		nn.print_current_network();
	}

	for (float x : nn.feed(inp)) {
		std::cout << x << " ";
	}

	return 0;

	std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)>
	    window{nullptr, SDL_DestroyWindow};
	std::unique_ptr<SDL_Renderer, decltype(&SDL_DestroyRenderer)> renderer{nullptr, SDL_DestroyRenderer};

	{
		SDL_Window *w;
		SDL_Renderer *r;

		if (!SDL_CreateWindowAndRenderer("Window", 320, 240, SDL_WINDOW_RESIZABLE, &w, &r)) {
			std::cout << "Window/Renderer creation fail: " << SDL_GetError() << "\n";
			return 1;
		}
		window.reset(w);
		renderer.reset(r);
	}
	while (true) {
		SDL_Event event;
		SDL_AppResult result;

		while (SDL_PollEvent(&event)) {
			if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
				return 0;
			}
		}
	}
}
