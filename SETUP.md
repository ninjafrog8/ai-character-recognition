## Setup

This project uses SDL3

## Running the project


`make train` to train a new model using a provided dataset at the path. It will automatically be saved to an appdata path. This will also create an SDL window to view the numbers as it is being trained, and write the predictions vs answers of the model for each training case
`make run` to open an SDL window and draw. It will automatically load the model saved to the appdata path.



## Dependencies

This project was developed on Windows

Needs C++ build tools - CMake, Ninja and a working compiler, (I used clang)

This project uses SDL3, it needs to be installed to a folder first, then modify the makefile variable to point to that folder
(and it will automatically be linked)



