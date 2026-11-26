def show_menu() -> None:
    print("\nBayesian Lumped Element")
    print("1. Run")
    print("2. About")
    print("3. Exit")


def main() -> None:
    while True:
        show_menu()
        choice = input("Choose an option: ").strip()

        if choice == "1":
            print("Console app is running.")
        elif choice == "2":
            print("This project is a Python console application.")
        elif choice == "3":
            print("Goodbye!")
            break
        else:
            print("Invalid option. Please choose 1, 2, or 3.")


if __name__ == "__main__":
    main()
