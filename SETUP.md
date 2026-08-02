## Setup

This project uses SDL, it needs to be installed to a folder first, then modify the makefile variable to be that path
(and it will automatically be linked)

## Running the project


`Make train` to train a new model using a provided dataset at the path. It will automatically be saved to an appdata path. This will also create an SDL window to view the data as it is being trained, and write the predictions vs answers of the model for each training case
`Make run` to open an SDL window and draw. It will automatically load the model saved to the appdata path.






