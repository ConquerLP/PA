from path_optimizer import load_path, calculate_optimized_path, export_optimized_path
from path_diagrams import show_diagrams


def main():
    try:
        segments, total_length = load_path()
        result = calculate_optimized_path(segments, total_length)
        export_optimized_path(result)
    except (ValueError, OSError) as error:
        print("Error:", error)
        return
    print(f"Total time: {result.total_time:.9f} s")
    show_diagrams(result)


if __name__ == "__main__":
    main()
