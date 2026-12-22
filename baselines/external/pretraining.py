"""Author MSE-only updates with derivative diagnostics evaluated at log steps."""
import time
import torch
import deepymod_torch.training as native


def train_mse_equivalent(model, data, target, optimizer, max_iterations, loss_func_args=None):
    start_time = time.time()
    number_of_terms = [coeff_vec.shape[0] for coeff_vec in model(data)[3]]
    board = native.Tensorboard(number_of_terms)
    print("| Iteration | Progress | Time remaining |     Cost |      MSE |      Reg |       L1 |")
    for iteration in torch.arange(0, max_iterations + 1):
        if iteration % 100 == 0:
            prediction, time_deriv_list, sparse_theta_list, coeff_vector_list = model(data)
            coeff_vector_scaled_list = native.scaling(
                coeff_vector_list, sparse_theta_list, time_deriv_list
            )
        else:
            prediction = model.network(data)
        loss_mse = native.mse_loss(prediction, target)
        loss = torch.sum(loss_mse)
        if iteration % 100 == 0:
            native.progress(iteration, start_time, max_iterations, loss.item(), loss.item(), 0, 0)
            board.write(
                iteration,
                loss,
                loss_mse,
                [0 for _ in loss_mse],
                [0 for _ in loss_mse],
                coeff_vector_list,
                coeff_vector_scaled_list,
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    board.close()
