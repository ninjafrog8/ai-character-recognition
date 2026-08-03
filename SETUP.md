## Setup

This project uses C++ build tools with SDL3

## Dependencies

This project was developed on Windows

Needs C++ build tools - CMake, Ninja and a working compiler, (I used clang)

This project uses SDL3, it needs to be built to a folder on your system first, then modify the makefile variable to point to that folder
(and it will automatically be linked when you run the project)

To train the model, you will need to provide training data. Unzip the sample provided in assets/, and update make to point to the csv *file* (not the directory)

## Running the project

Start by running `make reload` followed by `make build` - if there are any errors then it is likely the tooling or missing SDL
This will build your executables

`make train` will run an executable to train a new model using a provided dataset at the path. It will automatically be saved to an appdata path. This will also create an SDL window to view the numbers as it is being trained, and write the predictions vs answers of the model for each training case

`make run` will run an executable to open an SDL window and draw. It will automatically load the model saved to the appdata path.

- decided to do something a bit simple - jsut wanted to see it work - draw using left click, some keybinds for some functions (no buttons) and press space will format the data (visible on screen) by antialiassing and shifting center to the middle and forward pass it through the network - printing the output and top prediction


