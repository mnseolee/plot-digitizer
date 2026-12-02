# Plot Digitizer (NE111 project)

A Streamlit web app that extracts x-y data from an image of a graph.

- Upload PNG, JPG, GIF, TIFF, BMP or WebP images (colour or greyscale, including 16-bit TIFF)
- 3-point calibration with linear, log or semi-log axes; rotated scans are handled automatically
- Multiple named datasets, each in its own colour; undo/redo, remove or clear points, delete datasets
- Live editable table of points: editing a value moves its marker on the image
- Zoom with a clickable overview map for precise clicks
- CSV export: row 1 = dataset names, row 2 = axis labels, then x/y values

Run locally:

```
uv run streamlit run app.py
```
