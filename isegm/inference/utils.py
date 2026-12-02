from isegm.utils.serialization import load_model


def load_single_is_model(state_dict, device, strict=False, **kwargs):
    model = load_model(state_dict['config'], **kwargs)
    model.load_state_dict(state_dict['state_dict'], strict=strict)

    for param in model.parameters():
        param.requires_grad = False
    model.to(device)
    model.eval()

    return model
