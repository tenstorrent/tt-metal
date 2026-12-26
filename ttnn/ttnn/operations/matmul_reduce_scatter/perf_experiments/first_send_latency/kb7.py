pd.KB_MAX = int(__import__("os").environ.get("FSL_KB", "7"))
print("[fsl] KB_MAX", pd.KB_MAX, flush=True)
