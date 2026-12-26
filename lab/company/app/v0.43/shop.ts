import { store } from './store';
import { api } from './api';

const MICROS = 1_000_000;

// The server writes one row into `purchases` for each call.
export async function buy(sku: string) {
  const receipt = await store.purchase(sku);
  await api.post('/purchases', {
    sku,
    price: Math.round(receipt.usd * MICROS), // money is an integer: 1.99 dollars = 1990000
    env: receipt.isTestCard ? 'sandbox' : 'prod', // testers pay with test cards (FL-311)
  });
}

export const CATALOG = ['gems_small', 'gems_big', 'starter', 'skip_pack'];
