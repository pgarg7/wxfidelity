"""The paper's figures (the [figures] extra): ``hmas figures [NAME ...]`` or ``hmas.figures.paper.draw(cfg)``.

Every figure is drawn from the JSON tables (and a few per-file records) in the results folder, at its printed size,
as vector PDF, 600-dpi PNG, LZW-compressed TIFF and a source-data CSV. Fonts: Liberation Sans from settings
``paths.fonts`` (``hmas prepare fonts``); the event maps (Supp. Fig. S16) need the Natural Earth layers in
``paths.natural_earth`` (``hmas prepare natural-earth``).
"""
