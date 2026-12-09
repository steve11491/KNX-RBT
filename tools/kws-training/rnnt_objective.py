"""Exact blank-path handling for empty-transcription background utterances."""


def blank_path_nll(logits, lengths, blank_id):
    import torch
    mask = torch.arange(logits.shape[1],device=logits.device).unsqueeze(0) < lengths.unsqueeze(1)
    blank_log_probs = logits.float().log_softmax(dim=-1)[...,blank_id]
    return -blank_log_probs.masked_select(mask).sum()


def rnnt_losses(model, x, lengths, labels, prune_range=5, lm_scale=0.25):
    """Sum ordinary RNN-T loss and exact S=0 loss without inventing phone targets.

    For empty labels there is exactly one valid RNN-T path: emit blank at
    every encoder time step. Pruning a label window is unnecessary and k2's
    standard pruned loss requires S>=1. Keep the same smoothed auxiliary loss.
    """
    import torch
    import k2
    simple = x.new_zeros(())
    full = x.new_zeros(())
    nonempty = [i for i,label in enumerate(labels) if label]
    empty = [i for i,label in enumerate(labels) if not label]
    if nonempty:
        selected = torch.tensor(nonempty,device=x.device)
        target_labels = [labels[i] for i in nonempty]
        selected_lengths = lengths.index_select(0,selected)
        selected_x = x.index_select(0,selected)[:,:int(selected_lengths.max())]
        result = model(selected_x,selected_lengths,k2.RaggedTensor(target_labels),
                       prune_range=min(prune_range,max(map(len,target_labels))+1),lm_scale=lm_scale,am_scale=0.0)
        simple = simple + result[0]
        full = full + result[1]
    if empty:
        selected = torch.tensor(empty,device=x.device)
        selected_lengths = lengths.index_select(0,selected)
        selected_x = x.index_select(0,selected)[:,:int(selected_lengths.max())]
        encoded, encoded_lengths = model.forward_encoder(selected_x,selected_lengths)
        blank = model.decoder.blank_id
        context = torch.full((len(empty),1),blank,device=x.device,dtype=torch.int64)
        decoded = model.decoder(context)
        logits = model.joiner(encoded.unsqueeze(2),decoded.unsqueeze(1)).squeeze(2)
        full = full + blank_path_nll(logits,encoded_lengths,blank)
        boundary = torch.zeros((len(empty),4),dtype=torch.int64,device=x.device)
        boundary[:,3] = encoded_lengths
        auxiliary = k2.rnnt_loss_smoothed(lm=model.simple_lm_proj(decoded).float(),am=model.simple_am_proj(encoded).float(),
                    symbols=torch.empty((len(empty),0),device=x.device,dtype=torch.int64),termination_symbol=blank,
                    lm_only_scale=lm_scale,am_only_scale=0.0,boundary=boundary,reduction="sum",return_grad=False)
        simple = simple + auxiliary
    return simple, full
