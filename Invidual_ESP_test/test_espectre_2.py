import asyncio
import aioesphomeapi

MOTION_KEY = 2615596224
MOVEMENT_KEY = 3421892797
THRESHOLD_KEY = 548434750


async def main():
    api = aioesphomeapi.APIClient(
        "espectre-s3-2.local",
        6053
    )

    print("Connecting to ESPectre...")
    await api.connect(login=True)

    print("Connected!")

    print("Watching for movement...\n")

    def state_callback(state):
        if state.key == MOVEMENT_KEY:
            print(f"Movement Score: {state.state:.2f}")

        elif state.key == MOTION_KEY:
            if state.state:
                print("Motion: YES")
            else:
                print("Motion: NO")

        elif state.key == THRESHOLD_KEY:
            print(f"Threshold: {state.state:.2f}")

    api.subscribe_states(state_callback)

    try:
        while True:
            await asyncio.sleep(1)

    except KeyboardInterrupt:
        print("\nStopping...")

    finally:
        await api.disconnect()


asyncio.run(main())
