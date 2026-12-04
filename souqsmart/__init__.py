"""SouqSmart package. Source of truth: notebooks/SouqSmart.ipynb (its %%writefile cells generate these files)."""


def __getattr__(name):  # lazy so modules can be written/imported one at a time
    if name in ("ShopperAgent", "verify_prices"):
        from . import agent
        return getattr(agent, name)
    raise AttributeError(name)
