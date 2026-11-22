"""Print NVIDIA CUDA availability and versions."""
def main():
    try:
        import torch
    except ImportError:
        print('PyTorch not installed. Install a suitable CUDA build from pytorch.org.')
        return
    print('PyTorch:', torch.__version__)
    print('CUDA build:', torch.version.cuda)
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f'GPU {i}: {p.name}, VRAM {p.total_memory / 1024**3:.1f} GiB')
if __name__ == '__main__':
    main()
