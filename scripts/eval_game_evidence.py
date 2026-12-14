"""供营业回放和门禁共用的牌局身份及席位证据校验。"""


def single_self_registered_seat(game: dict, customer_id: str) -> bool:
    """本人单独委托组桌的回放须同时核对在席人、登记人和实际席数，排除代约。"""
    return bool(customer_id) and [
        (seat.get("customer_id"), seat.get("registered_by_customer_id"), seat.get("seat_count"))
        for seat in game.get("participants", ()) if seat.get("status") in {"joined", "confirmed"}
    ] == [(customer_id, customer_id, 1)]
