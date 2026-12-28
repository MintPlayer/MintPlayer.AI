# Notices

Parts of this library follow [Basic Pitch](https://github.com/spotify/basic-pitch), Copyright 2022 Spotify AB, under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

| Files | After |
|---|---|
| `pg/front.pg` | the tone filters of Basic Pitch's network and how their outcome is laid out, written anew. What comes after the filters (the level against the loudest tone) is our own |
| `pg/notes.pg` | how Basic Pitch's `note_creation` gets notes out of a network, written anew and shortened |

The numbers of the filters are **not** in this repository. They come from the weights of Basic Pitch, and whoever uses
`Front` brings them along, with the licence and this notice.

The other files are our own.
