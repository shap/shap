import warnings

import numpy as np
from packaging import version

from .._explainer import Explainer
from .deep_utils import _check_additivity


class PyTorchDeep(Explainer):
    def __init__(self, model, data):
        import torch

        if version.parse(torch.__version__) < version.parse("0.4"):
            warnings.warn("Your PyTorch version is older than 0.4 and not supported.")

        # check if we have multiple inputs
        self.multi_input = False
        if isinstance(data, list):
            self.multi_input = True
        if not isinstance(data, list):
            data = [data]
        self.data = data
        self.layer = None
        self.input_handle = None
        self.interim = False
        self.interim_inputs_shape = None
        self.expected_value = None  # to keep the DeepExplainer base happy
        if isinstance(model, tuple):
            self.interim = True
            model, layer = model
            model = model.eval()
            self.layer = layer
            self.add_target_handle(self.layer)

            # if we are taking an interim layer, the 'data' is going to be the input
            # of the interim layer; we will capture this using a forward hook
            with torch.no_grad():
                _ = call_on_copies(model, data)
                interim_inputs = self.layer.target_input
                if isinstance(interim_inputs, tuple):
                    # this should always be true, but just to be safe
                    self.interim_inputs_shape = [i.shape for i in interim_inputs]
                else:
                    self.interim_inputs_shape = [interim_inputs.shape]
            self.target_handle.remove()
            del self.layer.target_input
        self.model = model.eval()

        self.multi_output = False
        self.num_outputs = 1
        with torch.no_grad():
            outputs = call_on_copies(model, data)

            # also get the device everything is running on
            self.device = outputs.device
            if outputs.shape[1] > 1:
                self.multi_output = True
                self.num_outputs = outputs.shape[1]
            self.expected_value = outputs.mean(0).cpu().numpy()

    def add_target_handle(self, layer):
        input_handle = layer.register_forward_hook(get_target_input)
        self.target_handle = input_handle

    def add_handles(self, model):
        """Add handles to all non-container layers in the model."""
        handles_list = []
        # modules() returns a module which is used in several places only once
        for module in model.modules():
            if not list(module.children()):  # leaves
                handles_list.append(module.register_forward_pre_hook(start_call))
                handles_list.append(module.register_forward_hook(finish_call))
        return handles_list

    def gradient(self, idx, inputs):
        import torch

        self.model.zero_grad()
        X = [x.requires_grad_() for x in inputs]
        outputs = call_on_copies(self.model, X)
        selected = [val for val in outputs[:, idx]]
        grads = []
        if self.interim:
            interim_inputs = self.layer.target_input
            for idx, input in enumerate(interim_inputs):
                grad = torch.autograd.grad(
                    selected, input, retain_graph=True if idx + 1 < len(interim_inputs) else None, allow_unused=True
                )[0]
                if grad is not None:
                    grad = grad.cpu().numpy()
                else:
                    grad = torch.zeros_like(X[idx]).cpu().numpy()
                grads.append(grad)
            del self.layer.target_input
            return grads, [i.detach().cpu().numpy() for i in interim_inputs]
        else:
            for idx, x in enumerate(X):
                grad = torch.autograd.grad(
                    selected, x, retain_graph=True if idx + 1 < len(X) else None, allow_unused=True
                )[0]
                if grad is not None:
                    grad = grad.cpu().numpy()
                else:
                    grad = torch.zeros_like(x).cpu().numpy()
                grads.append(grad)
            return grads

    def shap_values(self, X, ranked_outputs=None, output_rank_order="max", check_additivity=True):
        import torch
        # X ~ self.model_input
        # X_data ~ self.data

        # check if we have multiple inputs
        if not self.multi_input:
            assert not isinstance(X, list), "Expected a single tensor model input!"
            X = [X]
        else:
            assert isinstance(X, list), "Expected a list of model inputs!"

        X = [x.detach().to(self.device) for x in X]

        model_output_values = None

        if ranked_outputs is not None and self.multi_output:
            with torch.no_grad():
                model_output_values = call_on_copies(self.model, X)
            # rank and determine the model outputs that we will explain
            if output_rank_order == "max":
                _, model_output_ranks = torch.sort(model_output_values, descending=True)
            elif output_rank_order == "min":
                _, model_output_ranks = torch.sort(model_output_values, descending=False)
            elif output_rank_order == "max_abs":
                _, model_output_ranks = torch.sort(torch.abs(model_output_values), descending=True)
            else:
                emsg = "output_rank_order must be max, min, or max_abs!"
                raise ValueError(emsg)
            model_output_ranks = model_output_ranks[:, :ranked_outputs]
        else:
            model_output_ranks = (
                torch.ones((X[0].shape[0], self.num_outputs)).int() * torch.arange(0, self.num_outputs).int()
            )

        # add the gradient handles
        handles = self.add_handles(self.model)
        if self.interim:
            self.add_target_handle(self.layer)

        try:
            # compute the attributions
            output_phis = []
            for i in range(model_output_ranks.shape[1]):
                phis = []
                if self.interim:
                    for k in range(len(self.interim_inputs_shape)):
                        phis.append(np.zeros((X[0].shape[0],) + self.interim_inputs_shape[k][1:]))
                else:
                    for k in range(len(X)):
                        phis.append(np.zeros(X[k].shape))
                for j in range(X[0].shape[0]):
                    # tile the inputs to line up with the background data samples
                    tiled_X = [
                        X[t][j : j + 1].repeat(
                            (self.data[t].shape[0],) + tuple([1 for k in range(len(X[t].shape) - 1)])
                        )
                        for t in range(len(X))
                    ]
                    joint_x = [torch.cat((tiled_X[t], self.data[t]), dim=0) for t in range(len(X))]
                    # run attribution computation graph
                    feature_ind = model_output_ranks[j, i]
                    sample_phis = self.gradient(feature_ind, joint_x)
                    # assign the attributions to the right part of the output arrays
                    if self.interim:
                        sample_phis, output = sample_phis
                        x, data = [], []
                        for k in range(len(output)):
                            x_temp, data_temp = np.split(output[k], 2)
                            x.append(x_temp)
                            data.append(data_temp)
                        for t in range(len(self.interim_inputs_shape)):
                            phis[t][j] = (sample_phis[t][self.data[t].shape[0] :] * (x[t] - data[t])).mean(0)
                    else:
                        for t in range(len(X)):
                            phis[t][j] = (
                                (
                                    torch.from_numpy(sample_phis[t][self.data[t].shape[0] :]).to(self.device)
                                    * (X[t][j : j + 1] - self.data[t])
                                )
                                .cpu()
                                .detach()
                                .numpy()
                                .mean(0)
                            )
                output_phis.append(phis[0] if not self.multi_input else phis)
        finally:
            # cleanup; also if the model failed, in which case some calls are not finished
            for handle in handles:
                handle.remove()
            if self.interim:
                self.target_handle.remove()
            for module in self.model.modules():
                end_call(module)

        # check that the SHAP values sum up to the model output
        if check_additivity:
            if model_output_values is None:
                with torch.no_grad():
                    model_output_values = call_on_copies(self.model, X)

            _check_additivity(self, model_output_values.cpu(), output_phis)

        if isinstance(output_phis, list):
            # in this case we have multiple inputs and potentially multiple outputs
            if isinstance(output_phis[0], list):
                output_phis = [np.stack([phi[i] for phi in output_phis], axis=-1) for i in range(len(output_phis[0]))]
            # multiple outputs case
            else:
                output_phis = np.stack(output_phis, axis=-1)
        if ranked_outputs is not None:
            return output_phis, model_output_ranks
        else:
            return output_phis


def call_on_copies(model, inputs):
    """Call the model on copies of its inputs, since it may modify them in-place.

    This keeps the background data and the samples of the caller unchanged. It is also
    needed for gradients, as a leaf which requires a gradient can't be modified in-place.
    """
    return model(*[x.clone() for x in inputs])


# Module hooks


class ModuleCall:
    """The tensors of a single call of an nn.Module, used to compute its deeplift gradient.

    A module can be called several times in one forward pass (e.g. the ReLU of a
    ResNet block), so the tensors are kept per call and not on the module.
    """

    def __init__(self, module, input, x):
        self.module = module
        self.input = input
        self.x = x.detach()
        self.y = None
        self.grad_output = None
        self.inplace = getattr(module, "inplace", False)

    def save_grad_output(self, grad_output):
        self.grad_output = grad_output

    def deeplift_grad(self, grad_input):
        """Replace the gradient of the input by the deeplift gradient"""
        # the op handlers read the interim tensors from the module
        self.module.x, self.module.y = self.x, self.y
        try:
            grads = op_handler[self.module.__class__.__name__](self.module, (grad_input,), (self.grad_output,))
        finally:
            del self.module.x, self.module.y
        return None if grads is None else grads[0]


def start_call(module, input):
    """The forward pre-hook which gives each call of a module its own copy of the
    input, so that the gradient can be changed for this call only
    """
    module_type = module.__class__.__name__
    if module_type not in op_handler:
        warnings.warn(f"unrecognized nn.Module: {module_type}")
        return None
    # cases where we don't need to change the gradient
    if op_handler[module_type].__name__ in ["passthrough", "linear_1d"]:
        return None

    x = input[0].clone()
    if not x.requires_grad:
        return None
    call = ModuleCall(module, input[0], x)
    x.register_hook(call.deeplift_grad)
    if call.inplace:
        # keep the input, it is needed for the deeplift gradient
        module.inplace = False
    module.shap_call = call
    return (x, *input[1:])


def end_call(module):
    """Remove the current call from the module, and restore the module"""
    call = module.__dict__.pop("shap_call", None)
    if call is not None and call.inplace:
        module.inplace = True
    return call


def finish_call(module, input, output):
    """The forward hook used to save the output of the call and its gradient"""
    call = end_call(module)
    if call is None:
        return None

    y = output[0] if isinstance(output, tuple) else output
    call.y = y.detach()
    y.register_hook(call.save_grad_output)
    original_input, call.input = call.input, None
    if call.inplace:
        # an in-place module overwrites its input and returns it
        return original_input.copy_(y)
    # return a copy, since the model may modify the output in-place
    return (y.clone(), *output[1:]) if isinstance(output, tuple) else y.clone()


def get_target_input(module, input, output):
    """A forward hook which saves the tensor - attached to its graph.
    Used if we want to explain the interim outputs of a model
    """
    try:
        del module.target_input
    except AttributeError:
        pass
    module.target_input = input


def passthrough(module, grad_input, grad_output):
    """No change made to gradients"""
    return None


def maxpool(module, grad_input, grad_output):
    import torch

    pool_to_unpool = {
        "MaxPool1d": torch.nn.functional.max_unpool1d,
        "MaxPool2d": torch.nn.functional.max_unpool2d,
        "MaxPool3d": torch.nn.functional.max_unpool3d,
    }
    pool_to_function = {
        "MaxPool1d": torch.nn.functional.max_pool1d,
        "MaxPool2d": torch.nn.functional.max_pool2d,
        "MaxPool3d": torch.nn.functional.max_pool3d,
    }
    delta_in = module.x[: int(module.x.shape[0] / 2)] - module.x[int(module.x.shape[0] / 2) :]
    dup0 = [2] + [1 for i in delta_in.shape[1:]]
    # we also need to check if the output is a tuple
    y, ref_output = torch.chunk(module.y, 2)
    cross_max = torch.max(y, ref_output)
    diffs = torch.cat([cross_max - ref_output, y - cross_max], 0)

    # all of this just to unpool the outputs
    with torch.no_grad():
        _, indices = pool_to_function[module.__class__.__name__](
            module.x, module.kernel_size, module.stride, module.padding, module.dilation, module.ceil_mode, True
        )
        xmax_pos, rmax_pos = torch.chunk(
            pool_to_unpool[module.__class__.__name__](
                grad_output[0] * diffs, indices, module.kernel_size, module.stride, module.padding, list(module.x.shape)
            ),
            2,
        )

    grad_input = [None for _ in grad_input]
    grad_input[0] = torch.where(
        torch.abs(delta_in) < 1e-7, torch.zeros_like(delta_in), (xmax_pos + rmax_pos) / delta_in
    ).repeat(dup0)

    return tuple(grad_input)


def linear_1d(module, grad_input, grad_output):
    """No change made to gradients."""
    return None


def nonlinear_1d(module, grad_input, grad_output):
    import torch

    delta_out = module.y[: int(module.y.shape[0] / 2)] - module.y[int(module.y.shape[0] / 2) :]

    delta_in = module.x[: int(module.x.shape[0] / 2)] - module.x[int(module.x.shape[0] / 2) :]
    dup0 = [2] + [1 for i in delta_in.shape[1:]]
    # handles numerical instabilities where delta_in is very small by
    # just taking the gradient in those cases
    grads = [None for _ in grad_input]
    grads[0] = torch.where(
        torch.abs(delta_in.repeat(dup0)) < 1e-6, grad_input[0], grad_output[0] * (delta_out / delta_in).repeat(dup0)
    )
    return tuple(grads)


op_handler = {}

# passthrough ops, where we make no change to the gradient
op_handler["Dropout3d"] = passthrough
op_handler["Dropout2d"] = passthrough
op_handler["Dropout"] = passthrough
op_handler["AlphaDropout"] = passthrough
op_handler["Identity"] = passthrough
op_handler["Flatten"] = passthrough

op_handler["Conv1d"] = linear_1d
op_handler["Conv2d"] = linear_1d
op_handler["Conv3d"] = linear_1d
op_handler["ConvTranspose1d"] = linear_1d
op_handler["ConvTranspose2d"] = linear_1d
op_handler["ConvTranspose3d"] = linear_1d
op_handler["Linear"] = linear_1d
op_handler["AvgPool1d"] = linear_1d
op_handler["AvgPool2d"] = linear_1d
op_handler["AvgPool3d"] = linear_1d
op_handler["AdaptiveAvgPool1d"] = linear_1d
op_handler["AdaptiveAvgPool2d"] = linear_1d
op_handler["AdaptiveAvgPool3d"] = linear_1d
op_handler["BatchNorm1d"] = linear_1d
op_handler["BatchNorm2d"] = linear_1d
op_handler["BatchNorm3d"] = linear_1d

op_handler["LeakyReLU"] = nonlinear_1d
op_handler["ReLU"] = nonlinear_1d
op_handler["ELU"] = nonlinear_1d
op_handler["Sigmoid"] = nonlinear_1d
op_handler["Tanh"] = nonlinear_1d
op_handler["Softplus"] = nonlinear_1d
op_handler["Softmax"] = nonlinear_1d
op_handler["SELU"] = nonlinear_1d
op_handler["GELU"] = nonlinear_1d
op_handler["SiLU"] = nonlinear_1d
op_handler["Mish"] = nonlinear_1d
op_handler["CELU"] = nonlinear_1d
op_handler["PReLU"] = nonlinear_1d
op_handler["ReLU6"] = nonlinear_1d
op_handler["Hardtanh"] = nonlinear_1d
op_handler["Hardsigmoid"] = nonlinear_1d
op_handler["Hardswish"] = nonlinear_1d
op_handler["LogSigmoid"] = nonlinear_1d
op_handler["Softsign"] = nonlinear_1d

op_handler["MaxPool1d"] = maxpool
op_handler["MaxPool2d"] = maxpool
op_handler["MaxPool3d"] = maxpool
