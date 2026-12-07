from flask import Flask

from interface import pages
from interface import api
from logic.lib_files import get_config

app = Flask(__name__)
app.register_blueprint(pages.bp)
app.register_blueprint(api.bp)

if __name__ == '__main__':
    cfg = get_config()
    app.run(
        host=str(cfg.get('portal_host', '127.0.0.1')),
        port=int(cfg.get('portal_port', 5000)),
        debug=False,
    )
