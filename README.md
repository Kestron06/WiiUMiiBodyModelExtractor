# Mii Maker Body Extractor
This set of scripts takes the Mii Maker file from Wii U and unpacks the sgarc.cmp as necessary, and then from there parses out the body models from a BFRES file for use with FFL scripts to render a full Mii.

## Installation
No `npm install` needed for this one, works solely with node builtins. Just place the two scripts into a folder, alongside the `main.sgarc.cmp` file from the Wii U Mii Maker. This file can be found on a real Wii U, using an FTP program, at `fs/content/main.sgarc.cmp`.

## Usage
To unzip/extract the `main.sgarc.cmp` file, run `node sgarcCmpUnpacker.js main.sgarc.cmp outDirectory`.
After that, the file will be unzipped into the files it contains. The 3D models for the bodies should now be located at `g3d/MiiBody/MiiBodyMiddle/MiiBodyMiddle.bfres`.
You can then run `node bodyExtractor.js MiiBodyMiddle.bfres`, appending anything relevant to the path to the bfres file depending on where you moved it or what you named the out directory.

This will then attempt to extract the 3D models as GLBs from within that file. For MiiBodyMiddle, this results in `MiiBodyMiddle_FemaleBody.glb` and `MiiBodyMiddle_MaleBody.glb`.

## Issues
This is probably not perfect and was also heavily LLM assisted in creation, but does extract the models in a T-Pose shape with a functional armature, so this should be a very good jumping off point for the task.

If you are looking to use these body files in place of the downloaded body files that have been historically used, this should be ultimately doable, but it is not a drop in replacement. Some tinkering will need to be done. From the limited amount of tinkering I have done already with my own projects, it does not look like a massive or tedious amount. The main things I've noticed is just posing the arms/legs as necessary (comes in a T Pose), and changing the head attachment point from previous FFL flows I've personally used.