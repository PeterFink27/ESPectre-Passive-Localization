import asyncio
import aioesphomeapi

HOST = "espectre-s3-2.local"
PORT = 6053

async def main():
    api = aioesphomeapi.APIClient(HOST, PORT)

    print("Connecting...")
    await api.connect(login=True)
    print("Connected!\n")

    entities, services = await api.list_entities_services()

    names = {}

    print("=== ENTITIES ===")

    for entity in entities:
        names[entity.key] = entity.name

        options = getattr(entity, "options", None)

        print(
            f"{type(entity).__name__} | "
            f"name: {entity.name} | "
            f"key: {entity.key} | "
            f"options: {options}"
        )

    print("\n=== CURRENT STATES ===")

    def state_callback(state):
        name = names.get(state.key, "Unknown")

        print(
            f"{name} | "
            f"key: {state.key} | "
            f"value: {state.state}"
        )

    api.subscribe_states(state_callback)

    # Give ESPHome time to send the current states
    await asyncio.sleep(5)

    await api.disconnect()


asyncio.run(main())
