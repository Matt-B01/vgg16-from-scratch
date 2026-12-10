# Notes on the VGG paper

## Architecture (Table 1, configuration D)

TODO

## Why 3x3 convolutions?

TODO: receptive field of 2 and 3 stacked 3x3 convs, parameter count vs one 7x7, extra ReLUs.

## Training details

TODO

## Initialisation

TODO

## Where the 138M parameters are

| Layer | Shape | Parameters |
|-------|-------|------------|
| conv1_1 | 3 -> 64 | |
| ... | | |
| fc6 | 25088 -> 4096 | |
| fc7 | 4096 -> 4096 | |
| fc8 | 4096 -> 1000 | |
| **Total** | | 138,357,544 |
