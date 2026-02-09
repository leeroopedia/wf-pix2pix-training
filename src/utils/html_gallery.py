"""HTML gallery generation using the dominate library.

Creates HTML files with image grids for visualizing training/test results.
"""

import dominate
from dominate.tags import meta, h3, table, tr, td, p, a, img, br
from pathlib import Path


class HTML:
    """Create and manage an HTML file for displaying images.

    Provides methods to add headers, image rows, and save the document.
    """

    def __init__(self, web_dir, title, refresh=0):
        """Initialize the HTML page.

        Args:
            web_dir: Directory to store the webpage. HTML file will be at
                     <web_dir>/index.html; images at <web_dir>/images/.
            title: The webpage title.
            refresh: Auto-refresh interval in seconds (0 = disabled).
        """
        self.title = title
        self.web_dir = Path(web_dir)
        self.img_dir = self.web_dir / "images"

        self.web_dir.mkdir(parents=True, exist_ok=True)
        self.img_dir.mkdir(parents=True, exist_ok=True)

        self.doc = dominate.document(title=title)
        if refresh > 0:
            with self.doc.head:
                meta(http_equiv="refresh", content=str(refresh))

    def get_image_dir(self):
        """Return the directory that stores images."""
        return self.img_dir

    def add_header(self, text):
        """Insert a header to the HTML file.

        Args:
            text: The header text.
        """
        with self.doc:
            h3(text)

    def add_images(self, ims, txts, links, width=400):
        """Add a row of images to the HTML file.

        Args:
            ims: List of image paths (relative to images/ directory).
            txts: List of captions shown on the website.
            links: List of hyperlinks for each image.
            width: Display width in pixels.
        """
        self.t = table(border=1, style="table-layout: fixed;")
        self.doc.add(self.t)
        with self.t:
            with tr():
                for im, txt, link in zip(ims, txts, links):
                    with td(style="word-wrap: break-word;", halign="center", valign="top"):
                        with p():
                            with a(href=Path("images") / link):
                                img(style=f"width:{width}px", src=Path("images") / im)
                            br()
                            p(txt)

    def save(self):
        """Save the current content to the HTML file."""
        html_file = self.web_dir / "index.html"
        with open(html_file, "wt") as f:
            f.write(self.doc.render())
