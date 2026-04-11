def main():
    data = [0] * 12
    rec = [0] * 12

    print("Enter 7 data bits (separated by space):")
    bits = list(map(int, input().split()))

    # Assign data bits to positions
    data[3], data[5], data[6], data[7], data[9], data[10], data[11] = bits

    # Calculate parity bits
    data[1] = data[3] ^ data[5] ^ data[7] ^ data[9] ^ data[11]
    data[2] = data[3] ^ data[6] ^ data[7] ^ data[10] ^ data[11]
    data[4] = data[5] ^ data[6] ^ data[7]
    data[8] = data[9] ^ data[10] ^ data[11]

    print("\nGenerated Hamming Code:", end=" ")
    for i in range(1, 12):
        print(data[i], end="")
    
    print("\n\nEnter received 11 bits:")
    rec_input = list(map(int, input().split()))
    for i in range(1, 12):
        rec[i] = rec_input[i-1]

    # Syndrome calculation
    s1 = rec[1] ^ rec[3] ^ rec[5] ^ rec[7] ^ rec[9] ^ rec[11]
    s2 = rec[2] ^ rec[3] ^ rec[6] ^ rec[7] ^ rec[10] ^ rec[11]
    s4 = rec[4] ^ rec[5] ^ rec[6] ^ rec[7]
    s8 = rec[8] ^ rec[9] ^ rec[10] ^ rec[11]

    error_pos = (s8 * 8) + (s4 * 4) + (s2 * 2) + s1

    if error_pos == 0:
        print("\nNo error detected.")
    else:
        print(f"\nError detected at position: {error_pos}")
        rec[error_pos] = 1 - rec[error_pos]  # Flip bit

        print("Corrected Code:", end=" ")
        for i in range(1, 12):
            print(rec[i], end="")

if __name__ == "__main__":
    main()