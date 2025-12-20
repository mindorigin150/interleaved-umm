import os
import argparse

def split_jsonl(input_path, lines_per_file=500):
    """
    Splits a JSONL file into multiple smaller files.
    
    Args:
        input_path (str): Path to the source .jsonl file.
        lines_per_file (int): Number of lines per output file.
    """
    # Extract file name and extension
    base_name, ext = os.path.splitext(input_path)
    
    with open(input_path, 'r', encoding='utf-8') as infile:
        file_idx = 1
        line_count = 0
        outfile = None
        
        for line in infile:
            # Create a new file every time the line limit is reached
            if line_count % lines_per_file == 0:
                if outfile:
                    outfile.close()
                
                output_path = f"{base_name}_part{file_idx}{ext}"
                outfile = open(output_path, 'w', encoding='utf-8')
                print(f"Writing to: {output_path}")
                file_idx += 1
            
            outfile.write(line)
            line_count += 1
            
        if outfile:
            outfile.close()
            
    print(f"Done. Split into {file_idx - 1} files.")

if __name__ == "__main__":
    # Setup command line arguments
    parser = argparse.ArgumentParser(description="Split a JSONL file into smaller parts.")
    parser.add_argument("input", help="Path to the input .jsonl file")
    parser.add_argument("-l", "--lines", type=int, default=500, help="Lines per file (default: 500)")
    
    args = parser.parse_args()
    
    if os.path.exists(args.input):
        split_jsonl(args.input, args.lines)
    else:
        print(f"Error: File {args.input} not found.")
