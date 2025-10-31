def get_device(prefer_gpu: bool = True) -> str:
    """
    Retorna 'cuda' se PyTorch estiver disponível e preferido; caso contrário 'cpu'.
    Não exige torch instalado: se não houver, cai em CPU.
    """
    if not prefer_gpu:
        return "cpu"
    try:
        import torch  # noqa: F401
        import torch.cuda  # noqa: F401
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
