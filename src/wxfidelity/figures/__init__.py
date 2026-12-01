"""The paper's figures (the [figures] extra): ``wxfidelity figures [NAME ...]`` or ``wxfidelity.figures.paper.draw(cfg)``.

Every figure is drawn from the JSON tables (and a few per-file records) in the results folder, at its printed size,
as vector PDF, 600-dpi PNG, LZW-compressed TIFF and a source-data CSV. Fonts: Liberation Sans from settings
``paths.fonts`` (``wxfidelity prepare fonts``); the event maps (Supp. Fig. S19) need the Natural Earth layers in
``paths.natural_earth`` (``wxfidelity prepare natural-earth``).
"""
