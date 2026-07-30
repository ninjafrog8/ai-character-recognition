
#include "SDL3/SDL_render.h"
#include "SDL3/SDL_video.h"
#include "draw.h"
#include "io.h"
#include "neural_network.h"
#include "train.h"
#include <SDL3/SDL.h>
#include <fstream>
#include <iostream>
#include <memory.h>
#include <string>

int main(int argc, char *argv[]) {

	std::string path = argv[1];
	std::cout << "Opening " << path << "...\n";

	int width = 320;
	int height = 320;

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

	std::ifstream file(path);

	if (!file.is_open()) {
		throw std::runtime_error("Could not open file: " + path);
	}

	std::string value;
	std::getline(file, value);

	std::vector<uint8_t> answers{};
	std::vector<float> input{};
	input.reserve(NUM_INPUTS * 6000);
	answers.reserve(6000);

	std::string line;
	std::cout << "loading...\n";

	while (std::getline(file, line)) {
		if (line.empty())
			continue;

		std::stringstream line_stream(line);
		std::string cell;

		if (std::getline(line_stream, cell, ',')) {
			answers.push_back(static_cast<uint8_t>(std::stoi(cell)));
		}

		while (std::getline(line_stream, cell, ',')) {
			input.push_back(std::stof(cell) / 255.0f);
		}
	}

	std::cout << "Loaded " << answers.size() << " samples.\n";

	for (int i = 0; i < 6000; i++) {

		float answer = answers[i];
		const std::span<const float, NUM_INPUTS> inp = std::span<const float, NUM_INPUTS>{input.begin() + i * NUM_INPUTS, input.begin() + (i + 1) * NUM_INPUTS};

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
		std::cout << " # guessed " << predicted_answer << " but was " << answer << "\n";

		train_classification(answer, outcome, nn);

		draw_grid(inp, r);
	}

	nn.print_current_network();
	save(nn);

	while (true) {

		SDL_GetWindowSizeInPixels(window.get(), &r.width, &r.height);

		// draw_grid(inp, r);

		SDL_Event event;
		SDL_AppResult result;

		while (SDL_PollEvent(&event)) {
			if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
				return 0;
			}
		}
	}
}
