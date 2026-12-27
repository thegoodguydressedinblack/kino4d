# Kino 4D

A browser-based **3D Hard-Surface, Polygon, Spline & NURBS Modeling Studio** inspired by **Maxon Cinema 4D**, powered by a custom zero-dependency WebGL2 PBR engine and true Quad/N-gon polygon mesh kernel.

## Features

- **Cinema 4D Camera & Viewport Workflow**
  - `1` + LMB (Pan), `2` + LMB / Wheel (Zoom), `3` + LMB (Orbit), plus `Alt` + LMB/MMB/RMB
  - `F1`–`F5` Viewport Layouts (Perspective, Top, Right, Front, 4-View Quad)
  - `E` Move, `R` Rotate, `T` Scale, `X`/`Y`/`Z` Axis Locks, `W` World/Object, `L` Axis Modification (Pivot)
  - Authentic C4D two-key shortcut popups (`M~`, `U~`, `K~`, `N~`)
- **Hard-Surface & Polygon Modeling**
  - True Quads & N-gons with Phong Angle smoothing and manual Crease/Phong breaks
  - Extrude (`D` / `M~T`), Extrude Inner / Inset (`I` / `M~W`), Multi-Segment Bevel (`M~S`), Loop / Path Cut (`K~L`), Plane Cut (`K~J`), Bridge (`B`), Close Polygon Hole (`M~D`), Dissolve (`M~N`), Weld (`M~Q`), Subdivide (`U~S`), Optimize (`U~O`), Solidify, Flip Normals (`U~R`)
  - Live Selection (`9`), Rectangle Selection (`0`), Loop Selection (`U~L`), Ring Selection (`U~B`), Grow/Shrink/Invert, Selection Tags
- **Splines, NURBS & CSG Boole Generators**
  - Parametric Splines (Circle, Rectangle, Star, n-Side, Cogwheel, Helix, Arc, L-Profile) + Interactive **Spline Pen**
  - Live NURBS Generators: **Extrude NURBS** (with Fillet Caps), **Lathe NURBS**, **Sweep NURBS** (Parallel Transport Framing), **Loft NURBS**
  - Live **Subdivision Surface (Catmull-Clark SDS)**, **Symmetry**, and **CSG Boole** (`Subtract`, `Union`, `Intersect`, `Without`) with `Q` toggle and `C` Make Editable
- **PBR Material System**
  - Material Manager with live sphere previews & drag-and-drop assignment (whole object or polygon selection slots)
  - Color/Albedo (custom image upload + procedural Brushed Metal, Carbon Fiber, Concrete, Hex Tech, Wood, UV Test Grid, Checker), Roughness, Metalness, Specular, Bump, Emission, Opacity
  - Per-tag UV projection (`UVW`, `Cubic`, `Spherical`, `Cylindrical`, `Flat`) with Tile & Offset
- **Import & Export**
  - **FBX** (ASCII & Binary 7.x import, FBX 7.4 ASCII export with Quads/N-gons for Cinema 4D)
  - **glTF 2.0 / GLB** (Import & Export)
  - **OBJ + MTL**, **STL (Binary & ASCII)**, **PLY**, and native `.k4d.json` project save/load

## Getting Started

```bash
npm install
npm run dev
```

Build a single self-contained offline HTML bundle (`dist/index.html`):

```bash
npm run build
```
