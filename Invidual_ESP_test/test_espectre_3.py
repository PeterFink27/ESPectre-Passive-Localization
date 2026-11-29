import asyncio
import aioesphomeapi


async def main():
    api = aioesphomeapi.APIClient(
        "espectre-s3-3.local",
        6053
    )

    print("Connecting to ESPectre...")

    try:
        await api.connect(login=True)
    except Exception as e:
        print(f"Connection failed: {e}")
        return

    print("Connected!")

    entities, services = await api.list_entities_services()

    motion_key = None
    movement_key = None
    threshold_key = None

    for entity in entities:
        name = entity.name.lower()

        if name == "motion":
            motion_key = entity.key
        elif name == "movement score":
            movement_key = entity.key
        elif name == "threshold":
            threshold_key = entity.key

    print("Watching for movement...\n")

    def state_callback(state):
        if state.key == movement_key:
            print(f"Movement Score: {state.state:.2f}")

        elif state.key == motion_key:
            if state.state:
                print("Motion: YES")
            else:
                print("Motion: NO")

        elif state.key == threshold_key:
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