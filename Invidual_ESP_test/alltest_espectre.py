import asyncio
import aioesphomeapi


# ============================================================
# ESP32 CONFIGURATION
# ============================================================

DEVICES = {
    "ESP32_1": "espectre-s3.local",
    "ESP32_2": "espectre-s3-2.local",
    "ESP32_3": "espectre-s3-3.local",
}


# ============================================================
# CONNECT TO ONE ESP32
# ============================================================

async def monitor_device(room_name, hostname):
    api = aioesphomeapi.APIClient(
        hostname,
        6053
    )

    print(f"Connecting to {room_name} ({hostname})...")

    try:
        await api.connect(login=True)
        print(f"{room_name}: Connected!")

        # Find the entity keys automatically.
        # This avoids hardcoding the motion/movement keys.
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

        print(
            f"{room_name}: Sensors found "
            f"(motion={motion_key}, movement={movement_key}, "
            f"threshold={threshold_key})"
        )

        # ----------------------------------------------------
        # Handle new readings from this ESP32
        # ----------------------------------------------------

        def state_callback(state):

            if state.key == movement_key:
                print(
                    f"[{room_name}] "
                    f"Movement Score: {state.state:.2f}"
                )

            elif state.key == motion_key:

                if state.state:
                    print(f"[{room_name}] Motion: YES")

                else:
                    print(f"[{room_name}] Motion: NO")

            elif state.key == threshold_key:
                print(
                    f"[{room_name}] "
                    f"Threshold: {state.state:.2f}"
                )

        api.subscribe_states(state_callback)

        # Keep connection alive
        while True:
            await asyncio.sleep(1)

    except Exception as e:
        print(f"{room_name}: ERROR - {e}")

    finally:
        await api.disconnect()


# ============================================================
# MAIN
# ============================================================

async def main():

    print("\n==============================")
    print("   APARTMENT MOTION TRACKER")
    print("==============================\n")

    tasks = []

    # Create one monitoring task for each ESP32
    for room_name, hostname in DEVICES.items():

        task = asyncio.create_task(
            monitor_device(room_name, hostname)
        )

        tasks.append(task)

    # Run all ESP32 connections simultaneously
    try:
        await asyncio.gather(*tasks)

    except KeyboardInterrupt:
        print("\nStopping apartment tracker...")

        for task in tasks:
            task.cancel()


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nTracker stopped.")