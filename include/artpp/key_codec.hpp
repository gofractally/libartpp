// SPDX-License-Identifier: MIT
// key_codec<Key> — the customization point that turns a typed key into the byte string
// the radix indexes on, and back. Specialize it for your own key types:
//
//   template<> struct artpp::key_codec<MyKey> {
//      static std::string_view encode(const MyKey& k, std::string& scratch);  // bytes for descent
//      static MyKey            decode(std::string_view bytes);                // bytes -> key
//   };
//
// encode() returns a view of the key's bytes: for already-contiguous keys (string-like,
// byte vectors) that's the key itself (zero-copy, `scratch` untouched); for others it
// serializes into `scratch` and returns a view of it. A codec may expose its own scratch
// type (`using scratch = ...`) — fixed-width codecs use a plain char buffer so the hot
// path never touches std::string machinery; the default scratch is std::string. decode()
// rebuilds the key from the stored bytes — which is exactly why iteration returns a Key and
// not a const Key&: a key has no stored object to reference, it is rebuilt on demand. The
// bytes handed to decode() belong to the iterator (or to a leaf), so a codec that decodes
// to a VIEW of them (the built-in std::string_view one) yields a key that is valid only
// until that iterator is advanced or destroyed.
//
// Built-ins: std::string, std::string_view, std::vector<uint8_t>, and integral types
// (fixed-width big-endian, sign-flipped for signed, so byte order == numeric order).
//
// A codec may also name its ENCODING with `static constexpr std::uint64_t image_id` (any
// non-zero number of your choosing; change it when the bytes change). A map stored in a
// file-backed line_pool records it, and attaching the store with a key type whose codec has
// another image_id is refused. Codecs without one are all "unknown" (0) and cannot be told
// apart. The string-like built-ins share one id: they encode the same bytes, so a store
// written with std::string keys opens with std::string_view keys.
#pragma once
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace artpp
{
   template <class Key, class = void>
   struct key_codec;  // primary template undefined — unsupported key types fail to compile

   // zero_copy codecs expose view(key) -> bytes (no buffer); the container then skips the
   // scratch object entirely on the hot path. Non-zero-copy codecs expose encode(key,
   // scratch) and serialize into scratch.
   namespace detail
   {
      inline constexpr std::uint64_t codec_id_bytes = 1;  // the key's bytes, verbatim
      // integral: big-endian, sign bit flipped; the width and signedness are the encoding
      constexpr std::uint64_t codec_id_integral(std::size_t width, bool is_signed) noexcept
      {
         return 2 | (std::uint64_t(width) << 8) | (std::uint64_t(is_signed) << 16);
      }
   }  // namespace detail

   template <>
   struct key_codec<std::string>
   {
      static constexpr std::uint64_t image_id = detail::codec_id_bytes;
      static constexpr bool   zero_copy = true;
      static std::string_view view(const std::string& k) noexcept { return k; }
      static std::string      decode(std::string_view b) { return std::string(b); }
   };

   template <>
   struct key_codec<std::string_view>
   {
      static constexpr std::uint64_t image_id = detail::codec_id_bytes;
      static constexpr bool   zero_copy = true;
      static std::string_view view(std::string_view k) noexcept { return k; }
      static std::string_view decode(std::string_view b) noexcept { return b; }  // zero-copy
   };

   template <>
   struct key_codec<std::vector<std::uint8_t>>
   {
      static constexpr std::uint64_t image_id = detail::codec_id_bytes;
      static constexpr bool   zero_copy = true;
      static std::string_view view(const std::vector<std::uint8_t>& k) noexcept
      {
         return std::string_view(reinterpret_cast<const char*>(k.data()), k.size());
      }
      static std::vector<std::uint8_t> decode(std::string_view b)
      {
         return std::vector<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(b.data()),
                                          reinterpret_cast<const std::uint8_t*>(b.data()) + b.size());
      }
   };

   // Integral keys: fixed-width big-endian so lexicographic byte order == numeric order;
   // signed keys flip the sign bit so negatives sort before positives. One byteswap +
   // memcpy each way (the old shift loops left encode unfolded), and a fixed char buffer
   // as scratch — no std::string resize/SSO machinery on the hot path. MEASURED (M5, 2M
   // random u64 keys, alternating-binary A/B vs the string-scratch + shift-loop version):
   // find 51.3 -> 29.9 ns/op (-42%), insert 79.8 -> 65.1 (-18%) — encode runs on every op.
   namespace detail
   {
      // The unsigned carrier of an integral key. std::make_unsigned rejects bool, which
      // encodes as one byte, 0x00 or 0x01 (false sorts before true).
      template <class I>
      struct key_uint : std::make_unsigned<I>
      {
      };
      template <>
      struct key_uint<bool>
      {
         using type = std::uint8_t;
      };
   }  // namespace detail
   template <class I>
   struct key_codec<I, std::enable_if_t<std::is_integral_v<I>>>
   {
      using U                 = typename detail::key_uint<std::remove_cv_t<I>>::type;
      static constexpr U SIGN = U(1) << (sizeof(U) * 8 - 1);
      static constexpr std::uint64_t image_id =
          detail::codec_id_integral(sizeof(U), std::is_signed_v<I>);
      struct scratch
      {
         char b[sizeof(U)];
      };
      // Every encoded key has exactly this many bytes. A codec that declares it lets the map
      // know at compile time that its tree cannot be deeper than that (see map::deep_possible_).
      static constexpr std::size_t max_encoded_bytes = sizeof(U);
      static constexpr U to_be(U u) noexcept  // host -> big-endian
      {
         if constexpr (std::endian::native == std::endian::little)
         {
#if defined(__cpp_lib_byteswap)
            u = std::byteswap(u);  // C++23
#else  // C++20 fallback: compiler byte-reverse intrinsics (same codegen)
            if constexpr (sizeof(U) == 2) u = U(__builtin_bswap16(uint16_t(u)));
            else if constexpr (sizeof(U) == 4) u = U(__builtin_bswap32(uint32_t(u)));
            else if constexpr (sizeof(U) == 8) u = U(__builtin_bswap64(uint64_t(u)));
            else if constexpr (sizeof(U) > 1)  // exotic widths (e.g. __int128): manual reverse
            { U r = 0; for (unsigned i = 0; i < sizeof(U); ++i) { r = U(r << 8) | U(u & 0xFFu); u = U(u >> 8); } u = r; }
#endif
         }
         return u;
      }
      static std::string_view encode(I k, scratch& s) noexcept
      {
         U u = U(k);
         if constexpr (std::is_signed_v<I>) u ^= SIGN;
         const U be = to_be(u);
         std::memcpy(s.b, &be, sizeof(U));
         return std::string_view(s.b, sizeof(U));
      }
      static I decode(std::string_view b) noexcept
      {
         U u;
         std::memcpy(&u, b.data(), sizeof(U));
         u = to_be(u);  // big-endian -> host (self-inverse)
         if constexpr (std::is_signed_v<I>) u ^= SIGN;
         return I(u);
      }
   };
}  // namespace artpp
